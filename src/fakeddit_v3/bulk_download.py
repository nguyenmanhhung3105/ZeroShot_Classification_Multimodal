"""Resumable min-five-word Fakeddit image acquisition; no training or test inference."""

import csv
import fcntl
import json
import os
import re
import shutil
import signal
import sqlite3
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from .acquisition import fetch_image
from .common import digest, file_hash, read_json, safe_path, write_json
from .dataset import SOURCES, WORD_RULES, image_identity, normalize_title, word_count


def _snapshot(output, value):
    temporary = output / "progress.json.tmp"
    write_json(temporary, value)
    os.replace(temporary, output / "progress.json")


def _initialize(db, config, source_identity):
    db.executescript("""CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
    CREATE TABLE IF NOT EXISTS items(n INTEGER PRIMARY KEY,id TEXT UNIQUE,split TEXT,label INTEGER,
    text TEXT,raw_title TEXT,word_count INTEGER,url TEXT,source_file TEXT,source_row INTEGER,
    source_sha256 TEXT,status TEXT DEFAULT 'pending',attempts INTEGER DEFAULT 0,receipt TEXT);
    CREATE INDEX IF NOT EXISTS state_queue ON items(status,n);""")
    if db.execute("SELECT value FROM meta WHERE key='initialized'").fetchone():
        return
    db.execute("DELETE FROM items")
    counts = {}
    excluded = {}
    for split, name in SOURCES.items():
        path = safe_path(config["sources"][split])
        eligible = skipped = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if not {"id", "clean_title", "6_way_label", "image_url"} <= set(reader.fieldnames or []):
                raise ValueError("Source columns missing")
            for number, row in enumerate(reader, 2):
                text = normalize_title(row["clean_title"])
                count = word_count(text, config.get("word_rule", "english_words_v1"))
                if count < 5:
                    skipped += 1
                    continue
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", row["id"]) or row["6_way_label"] not in list(
                    "012345"
                ):
                    raise ValueError("Invalid official ID or label; refuse silent source changes")
                db.execute(
                    "INSERT INTO items(id,split,label,text,raw_title,word_count,url,source_file,source_row,source_sha256) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (
                        row["id"],
                        split,
                        int(row["6_way_label"]),
                        text,
                        row["clean_title"],
                        count,
                        row["image_url"],
                        name,
                        number,
                        source_identity[split]["sha256"],
                    ),
                )
                eligible += 1
        if file_hash(path) != source_identity[split]["sha256"]:
            raise ValueError("Source changed while indexing")
        counts[split] = eligible
        excluded[split] = skipped
    db.execute("INSERT INTO meta VALUES(?,?)", ("counts", json.dumps(counts)))
    db.execute("INSERT INTO meta VALUES(?,?)", ("excluded_short_titles", json.dumps(excluded)))
    db.execute(
        "INSERT INTO meta VALUES(?,?)", ("word_rule", json.dumps(config.get("word_rule", "english_words_v1")))
    )
    db.execute("INSERT INTO meta VALUES(?,?)", ("initialized", "true"))
    db.commit()


def _progress(db, status, started):
    counts = dict(db.execute("SELECT status,COUNT(*) FROM items GROUP BY status"))
    split_counts = [
        dict(split=s, label=label, status=state, count=count)
        for s, label, state, count in db.execute(
            "SELECT split,label,status,COUNT(*) FROM items GROUP BY split,label,status"
        )
    ]
    downloaded = counts.get("downloaded", 0)
    failed = counts.get("failed", 0)
    total = sum(counts.values())
    return dict(
        status=status,
        total=total,
        downloaded=downloaded,
        failed=failed,
        pending=counts.get("pending", 0),
        running=counts.get("running", 0),
        min_words=5,
        word_rule=json.loads(db.execute("SELECT value FROM meta WHERE key='word_rule'").fetchone()[0])
        if db.execute("SELECT value FROM meta WHERE key='word_rule'").fetchone()
        else "english_words_v1",
        completed_attempts=downloaded + failed,
        all_images_available=downloaded == total,
        split_counts=split_counts,
        seconds_this_invocation=time.monotonic() - started,
        test_evaluated=False,
        replacement_images_used=0,
        pilot_ready=False,
        note="Source URL availability only; final cohort still requires dedup/audit. No unrelated image is substituted.",
    )


def _export(db, output):
    columns = [r[1] for r in db.execute("PRAGMA table_info(items)")]
    for filename, where in [("receipts.jsonl", "status='downloaded'"), ("failures.jsonl", "status='failed'")]:
        temporary = output / (filename + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for values in db.execute("SELECT * FROM items WHERE " + where + " ORDER BY n"):
                row = dict(zip(columns, values, strict=True))
                row["receipt"] = json.loads(row["receipt"]) if row["receipt"] else None
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, output / filename)


def download_cohort(config, output, *, fetch=None, stop_after=None, retry_delay=1.0):
    """Same fingerprint resumes; terminal failures stay terminal unless config/output is versioned."""
    if (
        config.get("version") != "fakeddit_min5_download_v1"
        or config.get("min_words") != 5
        or config.get("text_field") != "clean_title"
        or config.get("word_rule", "english_words_v1") not in WORD_RULES
    ):
        raise ValueError("Explicit min5 acquisition version required")
    if set(config.get("sources", {})) != set(SOURCES):
        raise ValueError("All three official splits required")
    workers = config.get("workers", 16)
    attempts = config.get("attempts", 3)
    reserve = config.get("reserve_bytes", 10 * 1024**3)
    if (
        not 1 <= workers <= 32
        or not 1 <= attempts <= 5
        or reserve < 0
        or stop_after is not None
        and stop_after < 1
    ):
        raise ValueError("Invalid resource limits")
    identities = {}
    for split, value in config["sources"].items():
        path = safe_path(value)
        if path.name != SOURCES[split]:
            raise ValueError("Official filename mismatch")
        identities[split] = {"path": str(path), "sha256": file_hash(path)}
    identity = {
        "config": config,
        "sources": identities,
        "word_pattern": "[A-Za-z]+(?:['’][A-Za-z]+)*",
        "image_layout": "images/{prefix}/{id}.jpg",
        "implementation_sha256": {
            name: file_hash(Path(__file__).parent / name)
            for name in ["bulk_download.py", "acquisition.py", "dataset.py"]
        },
    }
    fingerprint = digest(identity)
    output = safe_path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "download.lock").open("a+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A downloader is already running for this output") from error
        job = output / "job.json"
        if job.exists():
            if read_json(job)["fingerprint"] != fingerprint:
                raise ValueError("Source/config fingerprint changed; refuse resume")
        else:
            write_json(job, dict(fingerprint=fingerprint, identity=identity))
        lease.seek(0)
        lease.truncate()
        lease.write(str(os.getpid()) + "\n")
        lease.flush()
        db = sqlite3.connect(output / "downloads.sqlite", timeout=30)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        started = time.monotonic()
        stop = threading.Event()
        old_handlers = {}
        if fetch is None:

            def fetch(url, path):
                return fetch_image(
                    url,
                    path,
                    timeout=config.get("timeout_seconds", 15),
                    max_bytes=config.get("max_image_bytes", 32 * 1024 * 1024),
                    max_pixels=config.get("max_image_pixels", 50_000_000),
                )

        if threading.current_thread() is threading.main_thread():
            for sig in [signal.SIGINT, signal.SIGTERM]:
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda *_: stop.set())
        try:
            _snapshot(
                output,
                {
                    "status": "indexing_sources",
                    "min_words": 5,
                    "fingerprint": fingerprint,
                    "test_evaluated": False,
                },
            )
            _initialize(db, config, identities)
            db.execute("UPDATE items SET status='pending' WHERE status='running'")
            db.commit()
            # Verify persisted successes before reusing them after an interruption.
            for n, key, receipt in db.execute("SELECT n,id,receipt FROM items WHERE status='downloaded'"):
                path = output / "images" / key[:2] / (key + ".jpg")
                metadata = json.loads(receipt)
                if not path.is_file() or file_hash(path) != metadata["image_sha256"]:
                    if path.exists():
                        path.rename(path.with_suffix(".unverified"))
                    db.execute("UPDATE items SET status='pending',receipt=NULL WHERE n=?", (n,))
            db.commit()
            # Import only verified source-URL receipts, never arbitrary local images.
            for receipt_path in config.get("reuse_receipts", []):
                previous = read_json(receipt_path)
                for row in previous.get("records", []):
                    if row.get("status") != "downloaded":
                        continue
                    candidate = db.execute(
                        "SELECT n,url,status FROM items WHERE id=?", (row["id"],)
                    ).fetchone()
                    if not candidate or candidate[1] != row["image_url"] or candidate[2] != "pending":
                        continue
                    original = safe_path(row["image"])
                    if not original.is_file() or file_hash(original) != row["image_sha256"]:
                        continue
                    path = output / "images" / row["id"][:2] / (row["id"] + ".jpg")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.exists():
                        continue
                    shutil.copy2(original, path)
                    metadata = {
                        **image_identity(path),
                        "final_url": row.get("final_url", row["image_url"]),
                        "origin": "verified_prior_download",
                        "bytes": path.stat().st_size,
                    }
                    db.execute(
                        "UPDATE items SET status='downloaded',receipt=? WHERE n=?",
                        (json.dumps(metadata), candidate[0]),
                    )
                db.commit()
            semaphores = {}
            semaphore_lock = threading.Lock()

            def attempt(item):
                n, key, url, prior_attempts = item
                path = output / "images" / key[:2] / (key + ".jpg")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".part")
                host = urlsplit(url).hostname or ""
                with semaphore_lock:
                    semaphore = semaphores.setdefault(host, threading.BoundedSemaphore(4))
                last = None
                used = 0
                for index in range(attempts):
                    if stop.is_set():
                        return n, "pending", prior_attempts + used, None
                    if shutil.disk_usage(output).free < reserve:
                        stop.set()
                        return n, "pending", prior_attempts + used, {"reason": "DISK_RESERVE_REACHED"}
                    temporary.unlink(missing_ok=True)
                    used += 1
                    try:
                        with semaphore:
                            receipt = fetch(url, temporary)
                        metadata = {
                            **receipt,
                            **image_identity(temporary),
                            "bytes": temporary.stat().st_size,
                            "origin": "source_url",
                        }
                        if path.exists():
                            path.rename(path.with_suffix(".unverified"))
                        os.replace(temporary, path)
                        return n, "downloaded", prior_attempts + used, metadata
                    except PermissionError:
                        raise
                    except (HTTPError, URLError, TimeoutError, ValueError, OSError) as error:
                        temporary.unlink(missing_ok=True)
                        last = {"reason": type(error).__name__ + ": " + str(error), "url": url}
                        permanent = isinstance(error, HTTPError) and error.code not in [
                            408,
                            425,
                            429,
                            500,
                            502,
                            503,
                            504,
                        ]
                        permanent = permanent or isinstance(error, ValueError)
                        if permanent or index == attempts - 1:
                            break
                        stop.wait(retry_delay * 2**index)
                return n, "failed", prior_attempts + used, last

            futures = {}
            completed = 0
            last_update = 0.0
            state = "running"
            _snapshot(output, _progress(db, state, started))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while True:
                    if (output / "STOP").exists():
                        stop.set()
                        state = "paused_by_stop_file"
                    if shutil.disk_usage(output).free < reserve:
                        stop.set()
                        state = "paused_disk_reserve"
                    if stop_after is not None and completed + len(futures) >= stop_after:
                        slots = 0
                    else:
                        slots = workers - len(futures)
                    if stop_after is not None:
                        slots = min(slots, max(0, stop_after - completed - len(futures)))
                    if not stop.is_set() and slots > 0:
                        pending = list(
                            db.execute(
                                "SELECT n,id,url,attempts FROM items WHERE status='pending' ORDER BY n LIMIT ?",
                                (slots,),
                            )
                        )
                        for item in pending:
                            db.execute("UPDATE items SET status='running' WHERE n=?", (item[0],))
                            futures[pool.submit(attempt, item)] = item[0]
                        db.commit()
                    if not futures:
                        break
                    done, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED)
                    for future in done:
                        n, status, count, receipt = future.result()
                        futures.pop(future)
                        db.execute(
                            "UPDATE items SET status=?,attempts=?,receipt=? WHERE n=?",
                            (status, count, json.dumps(receipt) if receipt else None, n),
                        )
                        completed += 1
                    db.commit()
                    if time.monotonic() - last_update >= 10:
                        report = _progress(db, state, started)
                        _snapshot(output, report)
                        print(
                            json.dumps(
                                {
                                    k: report[k]
                                    for k in ["status", "total", "downloaded", "failed", "pending", "running"]
                                }
                            ),
                            flush=True,
                        )
                        last_update = time.monotonic()
                    if stop_after is not None and completed >= stop_after:
                        state = "paused_batch_limit"
                        stop.set()
            db.execute("UPDATE items SET status='pending' WHERE status='running'")
            db.commit()
            unfinished = db.execute("SELECT COUNT(*) FROM items WHERE status='pending'").fetchone()[0]
            if not unfinished:
                failures = db.execute("SELECT COUNT(*) FROM items WHERE status='failed'").fetchone()[0]
                state = "completed_with_failures" if failures else "completed"
            elif state == "running":
                state = "paused_interrupted"
            report = _progress(db, state, started)
            report["fingerprint"] = fingerprint
            _snapshot(output, report)
            _export(db, output)
            return report
        except BaseException as error:
            try:
                db.rollback()
                report = _progress(db, "failed_run", started)
                report["error"] = type(error).__name__ + ": " + str(error)
                _snapshot(output, report)
            except sqlite3.Error:
                _snapshot(
                    output,
                    {
                        "status": "failed_run",
                        "error": type(error).__name__ + ": " + str(error),
                        "min_words": 5,
                    },
                )
            raise
        finally:
            db.close()
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
