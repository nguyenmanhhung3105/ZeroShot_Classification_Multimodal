"""Bounded, class-balanced source sampling with explicit whole-sample replacements."""

import fcntl
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from .acquisition import fetch_image
from .common import digest, file_hash, read_json, safe_path, seal_files, verify_files, write_json
from .dataset import SOURCES, WORD_PATTERN, WORD_RULES, image_identity, word_count

VERSION = "fakeddit_balanced500_v3.1"


def plan_balanced(pool, *, quota=500, max_candidates=800, seed=20261130, word_rule="english_words_v2"):
    """Read frozen source index; rank metadata before any new network request."""
    if not 1 <= quota <= 500 or not quota <= max_candidates <= 1200:
        raise ValueError("Bounded quota/candidate budget required")
    if word_rule not in WORD_RULES:
        raise ValueError("Unsupported word protocol")
    pool = safe_path(pool)
    with (pool / "download.lock").open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("Stop full downloader before selecting a bounded cohort") from e
        db = sqlite3.connect(f"file:{pool / 'downloads.sqlite'}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        db.create_function("fold", 1, str.casefold, deterministic=True)
        db.create_function("current_words", 1, lambda text: word_count(text, word_rule), deterministic=True)
        db.create_function("rank_id", 3, lambda s, y, i: digest([VERSION, seed, s, y, i]))
        # One representative per full-source text group; quarantine cross-split/conflicting groups.
        db.execute(
            "CREATE TEMP TABLE eligible AS SELECT MIN(n) n FROM items WHERE current_words(text)>=5 GROUP BY fold(text) HAVING COUNT(DISTINCT split)=1 AND COUNT(DISTINCT label)=1"
        )
        db.execute("CREATE UNIQUE INDEX eligible_n ON eligible(n)")
        buckets = {}
        for split in SOURCES:
            for label in range(6):
                query = "SELECT i.* FROM items i JOIN eligible e USING(n) WHERE split=? AND label=? ORDER BY "
                # Save bandwidth using verified existing train pool; declare this availability condition.
                if split == "train":
                    query += "CASE WHEN status='downloaded' THEN 0 ELSE 1 END, "
                query += "rank_id(split,label,id) LIMIT ?"
                records = []
                for row in db.execute(query, (split, label, max_candidates)):
                    r = dict(row)
                    r["word_count"] = word_count(r["text"], word_rule)
                    raw_receipt = r.pop("receipt")
                    old = json.loads(raw_receipt) if raw_receipt else None
                    r["reuse"] = None
                    if r["status"] == "downloaded" and old:
                        r["reuse"] = dict(
                            path=str(pool / "images" / r["id"][:2] / (r["id"] + ".jpg")),
                            image_sha256=old["image_sha256"],
                        )
                    for key in ["n", "attempts", "status"]:
                        r.pop(key)
                    records.append(r)
                buckets[f"{split}:{label}"] = records
        db.close()
        job = read_json(pool / "job.json")
        plan = dict(
            version=VERSION,
            quota_per_class_per_split=quota,
            max_candidates_per_bucket=max_candidates,
            seed=seed,
            sources=job["identity"]["sources"],
            source_job_fingerprint=job["fingerprint"],
            min_words=5,
            text_field="clean_title",
            word_pattern=WORD_PATTERN,
            word_rule=word_rule,
            text_dedup="Full min5 metadata: casefold exact groups; cross-split/conflicting quarantine; minimum source row retained",
            selection="SHA256 rank, independent of model predictions; train prioritizes existing URL-verified availability pool; dev/test rank full eligible metadata",
            replacement="Next ranked whole sample in same split/class; every failure/quarantine logged; never swap an image under the same ID",
            pixel_dedup_scope="All attempted candidates in this bounded run; full-source unseen images cannot be audited",
            test_evaluated=False,
            buckets=buckets,
        )
        plan["fingerprint"] = digest(plan)
        return plan


def revise_balanced(plan, previous, context_folder):
    """Version a bounded plan after exact-tokenizer audit; preserve all exclusion evidence."""
    previous, context_folder = safe_path(previous), safe_path(context_folder)
    if read_json(previous / "progress.json")["status"] == "running":
        raise ValueError("Previous acquisition still running")
    verify_files(previous)
    verify_files(context_folder)
    audit = read_json(context_folder / "audit.json")
    if audit["plan_fingerprint"] != plan["fingerprint"]:
        raise ValueError("Context audit belongs to a different plan")
    latest = {}
    with (previous / "receipts.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            latest[row["id"]] = row
    revised = json.loads(json.dumps(plan))
    revised.pop("fingerprint")
    exclusions = []
    for bucket, records in revised["buckets"].items():
        keep = []
        for row in records:
            key = row["id"]
            if key not in audit["counts"]:
                raise ValueError("Missing exact-tokenizer audit for a candidate")
            if audit["counts"][key] > audit["context_length"]:
                exclusions.append(
                    dict(id=key, reason="TEXT_CONTEXT_EXCEEDED", token_count=audit["counts"][key])
                )
                continue
            old = latest.get(key)
            if old and old["status"] in ["rejected", "quarantined"]:
                exclusions.append(dict(id=key, reason=old["reason"]))
                continue
            row["context_token_count"] = audit["counts"][key]
            if old and old["status"] == "accepted":
                row["reuse"] = dict(path=old["image"], image_sha256=old["image_sha256"])
            keep.append(row)
        revised["buckets"][bucket] = keep
    revised.update(
        cohort="fakeddit_balanced500_ctx77_v3.2",
        parent_plan_fingerprint=plan["fingerprint"],
        prior_receipts_sha256=file_hash(previous / "receipts.jsonl"),
        prior_exclusions=exclusions,
        context_audit=dict(
            context_length=audit["context_length"],
            tokenizer_files=audit["tokenizer_files"],
            audit_sha256=file_hash(context_folder / "audit.json"),
            all_candidates_checked=True,
        ),
    )
    revised["fingerprint"] = digest(revised)
    return revised


def acquire_balanced(plan, output, *, fetch=None, workers=16, reserve_bytes=10 * 1024**3):
    if plan.get("version") != VERSION or not 1 <= workers <= 16 or reserve_bytes < 0:
        raise ValueError("Invalid bounded acquisition configuration")
    if digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan.get("fingerprint"):
        raise ValueError("Plan fingerprint mismatch")
    quota = plan["quota_per_class_per_split"]
    expected = {f"{s}:{y}" for s in SOURCES for y in range(6)}
    if set(plan["buckets"]) != expected or not 1 <= quota <= 500:
        raise ValueError("Three splits and six classes required")
    seen_ids = set()
    for bucket, records in plan["buckets"].items():
        if len(records) > plan["max_candidates_per_bucket"]:
            raise ValueError("Candidate budget exceeded")
        for r in records:
            if (
                f"{r['split']}:{r['label']}" != bucket
                or r["id"] in seen_ids
                or word_count(r["text"], plan.get("word_rule", "english_words_v1")) < 5
            ):
                raise ValueError("Candidate identity/quota mismatch")
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", r["id"]):
                raise ValueError("Unsafe candidate ID")
            seen_ids.add(r["id"])
    output = safe_path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    (output / "images").mkdir()
    accepted = {k: [] for k in plan["buckets"]}
    offset = Counter()
    pixels = {}
    blocked_pixels = set()
    host_locks = {}
    guard = threading.Lock()
    start = time.monotonic()
    reused = downloaded = rejected = 0
    fetch = fetch or (
        lambda u, p: fetch_image(u, p, timeout=15, max_bytes=32 * 1024**2, max_pixels=50_000_000)
    )

    def snapshot(state):
        counts = {k: len(v) for k, v in accepted.items()}
        missing = {k: quota - v for k, v in counts.items() if v < quota}
        value = dict(
            status=state,
            ready=not missing,
            counts=counts,
            missing=missing,
            quota_per_class_per_split=quota,
            reused=reused,
            downloaded_new=downloaded,
            rejected=rejected,
            attempted=sum(offset.values()),
            seconds=time.monotonic() - start,
            test_evaluated=False,
            backbone_inference_executed=False,
            selected_ids={
                s: [r["id"] for k, rs in accepted.items() if k.startswith(s + ":") for r in rs]
                for s in SOURCES
            },
        )
        write_json(output / "progress.tmp", value)
        os.replace(output / "progress.tmp", output / "progress.json")
        return value

    def attempt(row):
        path = output / "images" / row["id"][:2] / (row["id"] + ".jpg")
        path.parent.mkdir(exist_ok=True)
        use = row.get("reuse")
        if use:
            original = safe_path(use["path"])
            if original.is_file() and file_hash(original) == use["image_sha256"]:
                # Independent copies protect this frozen cohort from changes to the download pool.
                shutil.copy2(original, path)
                return row, path, {**image_identity(path), "origin": "verified_prior_source_url"}
        host = urlsplit(row["url"]).hostname or ""
        with guard:
            semaphore = host_locks.setdefault(host, threading.BoundedSemaphore(4))
        for retry in range(3):
            try:
                path.unlink(missing_ok=True)
                with semaphore:
                    receipt = fetch(row["url"], path)
                return (
                    row,
                    path,
                    {**receipt, **image_identity(path), "origin": "source_url", "attempts": retry + 1},
                )
            except PermissionError:
                raise
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
                path.unlink(missing_ok=True)
                permanent = (
                    isinstance(error, ValueError)
                    or isinstance(error, HTTPError)
                    and error.code not in [408, 425, 429, 500, 502, 503, 504]
                )
                if permanent or retry == 2:
                    return (
                        row,
                        path,
                        {"reason": type(error).__name__ + ": " + str(error), "attempts": retry + 1},
                    )
                time.sleep(2**retry)

    state = "running"
    with (
        (output / "receipts.jsonl").open("w", encoding="utf-8", buffering=1) as log,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def event(row, status, **extra):
            log.write(
                json.dumps(
                    dict(id=row["id"], split=row["split"], label=row["label"], status=status, **extra),
                    ensure_ascii=False,
                )
                + "\n"
            )

        try:
            while True:
                work = False
                for bucket, records in plan["buckets"].items():
                    if (output / "STOP").exists():
                        state = "paused_by_stop_file"
                        break
                    if shutil.disk_usage(output).free < reserve_bytes:
                        state = "paused_disk_reserve"
                        break
                    need = quota - len(accepted[bucket])
                    if need <= 0 or offset[bucket] >= len(records):
                        continue
                    rows = records[offset[bucket] : offset[bucket] + min(need, workers)]
                    offset[bucket] += len(rows)
                    work = True
                    # map yields plan order, so network completion timing cannot select the cohort.
                    for row, path, receipt in pool.map(attempt, rows):
                        if "reason" in receipt:
                            rejected += 1
                            event(row, "rejected", **receipt)
                            continue
                        if receipt["origin"] == "source_url":
                            downloaded += 1
                        else:
                            reused += 1
                        pixel = receipt["pixel_sha256"]
                        previous = pixels.get(pixel)
                        conflict = previous and (
                            previous["split"] != row["split"] or previous["label"] != row["label"]
                        )
                        if pixel in blocked_pixels or previous:
                            rejected += 1
                            reason = (
                                "CROSS_SPLIT_OR_LABEL_PIXEL_CONFLICT"
                                if conflict or pixel in blocked_pixels
                                else "WITHIN_SPLIT_PIXEL_DUPLICATE"
                            )
                            event(row, "rejected", reason=reason, **receipt)
                            path.unlink(missing_ok=True)
                            if conflict:
                                old_bucket = f"{previous['split']}:{previous['label']}"
                                accepted[old_bucket].remove(previous)
                                rejected += 1
                                blocked_pixels.add(pixel)
                                pixels.pop(pixel)
                                Path(previous["image"]).unlink(missing_ok=True)
                                event(previous, "quarantined", reason=reason, conflicting_id=row["id"])
                            continue
                        keep = {
                            **row,
                            **receipt,
                            "image": str(path),
                            "image_sha256": receipt["image_sha256"],
                            "group_id": digest([VERSION, pixel, row["text"].casefold()]),
                        }
                        accepted[bucket].append(keep)
                        pixels[pixel] = keep
                        event(row, "accepted", image=str(path), **receipt)
                    progress = snapshot(state)
                    if sum(offset.values()) % 128 < workers:
                        print(
                            json.dumps(
                                {
                                    k: progress[k]
                                    for k in ["status", "attempted", "reused", "downloaded_new", "missing"]
                                }
                            ),
                            flush=True,
                        )
                if state != "running" or not work or all(len(v) == quota for v in accepted.values()):
                    break
        except BaseException as error:
            report = snapshot("failed_run")
            report["error"] = type(error).__name__ + ": " + str(error)
            write_json(output / "progress.json", report)
            raise
    report = snapshot(
        "completed"
        if all(len(v) == quota for v in accepted.values())
        else state
        if state != "running"
        else "insufficient_candidates"
    )
    if report["ready"]:
        split_files = {}
        for split in SOURCES:
            folder = output / split
            folder.mkdir()
            with (
                (folder / "samples.jsonl").open("w", encoding="utf-8") as samples,
                (folder / "labels.jsonl").open("w", encoding="utf-8") as labels,
            ):
                for label in range(6):
                    for row in accepted[f"{split}:{label}"]:
                        sample = {
                            k: row[k]
                            for k in [
                                "id",
                                "split",
                                "text",
                                "raw_title",
                                "word_count",
                                "source_file",
                                "source_row",
                                "source_sha256",
                                "image",
                                "image_sha256",
                                "pixel_sha256",
                                "image_size",
                                "oriented_size",
                                "exif_orientation",
                                "group_id",
                            ]
                        }
                        if "context_token_count" in row:
                            sample["context_token_count"] = row["context_token_count"]
                        sample.update(
                            text_sha256=digest(row["text"]),
                            image_relative=str(Path(row["image"]).relative_to(output)),
                            status="accepted",
                        )
                        samples.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        labels.write(json.dumps(dict(id=row["id"], split=split, label=label)) + "\n")
            split_files[split] = {
                name: file_hash(folder / name) for name in ["samples.jsonl", "labels.jsonl"]
            }
        manifest = dict(
            version=VERSION,
            cohort=plan.get("cohort", VERSION),
            synthetic=False,
            selection={k: v for k, v in plan.items() if k != "buckets"},
            split_files=split_files,
            ready=True,
            test_evaluated=False,
            context_audit=plan.get("context_audit", "not_computed"),
            study_ready=False,
        )
        manifest["cohort_fingerprint"] = digest(manifest)
        write_json(output / "manifest.json", manifest)
    write_json(output / "audit.json", report)
    seal_files(output)
    return report
