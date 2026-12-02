"""Streaming TSV intake with a disk-backed connected-component dedup index."""

import csv
import html
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import ExitStack
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .common import VERSION, digest, exclusive_output, file_hash, safe_path, seal_files, write_json

SOURCES = {
    "train": "multimodal_train.tsv",
    "dev": "multimodal_validate.tsv",
    "test": "multimodal_test_public.tsv",
}
WORD_PATTERN = r"[A-Za-z]+(?:['’][A-Za-z]+)*"
WORD_RULES = ("english_words_v1", "english_words_v2")
SPACED_LETTERS = r"(?<![\w'’])[A-Za-z](?:\s+[A-Za-z]){2,}(?![\w'’])"


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        self.parts.append(" ")

    def handle_endtag(self, tag):
        self.parts.append(" ")

    def handle_entityref(self, name):
        self.parts.append("&" + name + ";")

    def handle_charref(self, name):
        self.parts.append("&#" + name + ";")


def normalize_title(text):
    parser = _Text()
    parser.feed(html.unescape(text))
    return " ".join(unicodedata.normalize("NFC", "".join(parser.parts)).split())


def word_audit(text, rule="english_words_v2"):
    """Count spaced lettering conservatively, without rewriting encoder input.

    Three or more whitespace-separated ASCII letters form one counting unit.
    This also groups spelled acronyms/initials; it does not infer missing words.
    Offsets refer to the input string, not an altered title.
    """
    if rule not in WORD_RULES:
        raise ValueError("Unsupported word protocol")
    raw_count = len(re.findall(WORD_PATTERN, text))
    runs = []
    if rule == "english_words_v2":
        for match in re.finditer(SPACED_LETTERS, text):
            letters = len(re.findall(r"[A-Za-z]", match.group()))
            runs.append(dict(start=match.start(), end=match.end(), text=match.group(), letters=letters))
    return dict(
        rule=rule,
        raw_count=raw_count,
        count=raw_count - sum(run["letters"] - 1 for run in runs),
        spaced_letter_runs=runs,
    )


def word_count(text, rule="english_words_v1"):
    # Default preserves historical callers. New intake must declare v2 explicitly.
    return word_audit(text, rule)["count"]


def image_identity(path):
    with Image.open(safe_path(path)) as original:
        original.load()
        orientation = original.getexif().get(274, 1)
        size = list(original.size)
        rgb = ImageOps.exif_transpose(original).convert("RGB")
        pixel_hash = digest([list(rgb.size), __import__("hashlib").sha256(rgb.tobytes()).hexdigest()])
    return dict(
        image_sha256=file_hash(path),
        pixel_sha256=pixel_hash,
        image_size=size,
        oriented_size=list(rgb.size),
        exif_orientation=orientation,
    )


def validate_config(config):
    if config.get("cohort") != "fakeddit_min5words_v3" or config.get("text_field") != "clean_title":
        raise ValueError("Explicit v3 cohort and clean_title required")
    if set(config.get("sources", {})) != set(SOURCES):
        raise ValueError("Three official sources required")
    if config.get("min_words") != 5 or config.get("word_rule") not in WORD_RULES:
        raise ValueError("Unsupported word protocol")
    if config.get("image_pattern") not in ["{id}.jpg", "{prefix}/{id}.jpg"]:
        raise ValueError("Explicit image pattern required")
    for split, path in config["sources"].items():
        safe_path(path)
        if Path(path).name != SOURCES[split]:
            raise ValueError("Official source filename mismatch")
    safe_path(config["image_root"])


def build_dataset(config, output, *, allow_source_access=False):
    validate_config(config)
    if not config.get("synthetic", False) and not allow_source_access:
        raise ValueError("Source access requires explicit authorization; use synthetic fixtures")
    with exclusive_output(output) as stage:
        db = sqlite3.connect(stage / "index.sqlite")
        db.executescript(
            "CREATE TABLE rows (n INTEGER PRIMARY KEY, parent INTEGER, split TEXT, label INTEGER, payload TEXT);"
            "CREATE TABLE keys (kind TEXT, val TEXT, n INTEGER, PRIMARY KEY(kind,val));"
        )
        counts = Counter()
        labels_before = Counter()
        rejects = Counter()

        def find(n):
            while True:
                parent = db.execute("SELECT parent FROM rows WHERE n=?", (n,)).fetchone()[0]
                if parent == n:
                    return n
                n = parent

        with (stage / "rejections.jsonl").open("w", encoding="utf-8") as rejection:

            def reject(record, reason):
                rejection.write(json.dumps({**record, "reason": reason}, ensure_ascii=False) + "\n")
                rejects[reason] += 1

            for split, source in config["sources"].items():
                path = safe_path(source)
                source_hash = file_hash(path)
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream, delimiter="\t")
                    if not {"id", "clean_title", "6_way_label"} <= set(reader.fieldnames or []):
                        raise ValueError("Missing source columns")
                    for number, raw in enumerate(reader, 2):
                        counts[split] += 1
                        record = dict(
                            id=raw.get("id", ""),
                            split=split,
                            source_file=path.name,
                            source_sha256=source_hash,
                            source_row=number,
                            raw_title=raw.get("clean_title") or "",
                            source_label=raw.get("6_way_label", ""),
                        )
                        text = normalize_title(record["raw_title"])
                        record.update(
                            text=text,
                            text_sha256=digest(text),
                            word_count=word_count(text, config["word_rule"]),
                        )
                        if not re.fullmatch(r"[A-Za-z0-9_-]+", record["id"]):
                            reject(record, "INVALID_ID")
                            continue
                        label_text = raw.get("6_way_label", "")
                        if label_text not in list("012345"):
                            reject(record, "INVALID_LABEL")
                            continue
                        label = int(label_text)
                        labels_before[f"{split}:{label}"] += 1
                        if record["word_count"] < 5:
                            reject(record, "TITLE_LT_5_WORDS")
                            continue
                        relative = config["image_pattern"].format(id=record["id"], prefix=record["id"][:2])
                        image = safe_path(Path(config["image_root"]) / relative)
                        if not image.is_relative_to(safe_path(config["image_root"])):
                            raise ValueError("Image path escape")
                        record["image"] = str(image)
                        try:
                            record.update(image_identity(image))
                        except FileNotFoundError:
                            reject(record, "MISSING_IMAGE")
                            continue
                        except PermissionError:
                            raise
                        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                            reject(record, "INVALID_IMAGE")
                            continue
                        n = db.execute(
                            "INSERT INTO rows(parent,split,label,payload) VALUES (0,?,?,?)",
                            (split, label, json.dumps(record, ensure_ascii=False)),
                        ).lastrowid
                        db.execute("UPDATE rows SET parent=? WHERE n=?", (n, n))
                        for kind, value in [
                            ("id", record["id"]),
                            ("pixel", record["pixel_sha256"]),
                            ("text", digest(text.casefold())),
                        ]:
                            old = db.execute(
                                "SELECT n FROM keys WHERE kind=? AND val=?", (kind, value)
                            ).fetchone()
                            if old:
                                a, b = find(n), find(old[0])
                                if a != b:
                                    db.execute("UPDATE rows SET parent=? WHERE n=?", (min(a, b), max(a, b)))
                            else:
                                db.execute("INSERT INTO keys VALUES (?,?,?)", (kind, value, n))
                db.commit()
            # Compression then SQL grouping; never materialize source rows in memory.
            for (n,) in db.execute("SELECT n FROM rows ORDER BY n"):
                db.execute("UPDATE rows SET parent=? WHERE n=?", (find(n), n))
            db.execute(
                "CREATE TABLE groups AS SELECT parent,COUNT(DISTINCT split) AS splits,COUNT(DISTINCT label) AS labels,MIN(n) AS first FROM rows GROUP BY parent"
            )
            after = Counter()
            kept = Counter()
            with ExitStack() as stack:
                sample_streams = {}
                label_streams = {}
                for split in SOURCES:
                    (stage / split).mkdir()
                    sample_streams[split] = stack.enter_context(
                        (stage / split / "samples.jsonl").open("w", encoding="utf-8")
                    )
                    label_streams[split] = stack.enter_context(
                        (stage / split / "labels.jsonl").open("w", encoding="utf-8")
                    )
                query = "SELECT r.n,r.parent,r.label,r.payload,g.splits,g.labels,g.first FROM rows r JOIN groups g ON r.parent=g.parent ORDER BY r.n"
                for n, parent, label, payload, splits, nlabels, first in db.execute(query):
                    record = json.loads(payload)
                    if splits > 1:
                        reject(record, "CROSS_SPLIT_DUPLICATE")
                        continue
                    if nlabels > 1:
                        reject(record, "CONFLICTING_DUPLICATE_LABEL")
                        continue
                    if n != first:
                        reject(record, "WITHIN_SPLIT_DUPLICATE")
                        continue
                    record["group_id"] = digest([config["cohort"], parent, record["id"]])
                    record.pop("source_label")
                    record["status"] = "accepted"
                    record["image_relative"] = str(
                        Path(record["image"]).relative_to(safe_path(config["image_root"]))
                    )
                    sample_streams[record["split"]].write(json.dumps(record, ensure_ascii=False) + "\n")
                    label_streams[record["split"]].write(
                        json.dumps(dict(id=record["id"], split=record["split"], label=label)) + "\n"
                    )
                    kept[record["split"]] += 1
                    after[f"{record['split']}:{label}"] += 1
        db.close()
        (stage / "index.sqlite").unlink()
        assert sum(counts.values()) == sum(kept.values()) + sum(rejects.values())
        write_json(
            stage / "audit.json",
            dict(
                source=dict(counts),
                kept=dict(kept),
                rejections=dict(rejects),
                labels_before=dict(labels_before),
                labels_after=dict(after),
            ),
        )
        manifest = dict(
            version=VERSION,
            cohort=config["cohort"],
            config=config,
            word_pattern=WORD_PATTERN,
            word_rule=config["word_rule"],
            spaced_letter_pattern=SPACED_LETTERS if config["word_rule"] == "english_words_v2" else None,
            normalization="HTML entity once; tags to space; NFC; whitespace",
            dedup="connected components: ID/pixels/casefold text",
            split_files={
                s: {name: file_hash(stage / s / name) for name in ["samples.jsonl", "labels.jsonl"]}
                for s in SOURCES
            },
            synthetic=config.get("synthetic", False),
        )
        manifest["cohort_fingerprint"] = digest(manifest)
        write_json(stage / "manifest.json", manifest)
        seal_files(stage)
    return manifest


def read_split(dataset, split):
    """Only open one explicitly allowed split; test has no reader in development."""
    from .common import read_json

    if split not in ["train", "dev"]:
        raise ValueError("Test reader disabled")
    root = safe_path(dataset)
    manifest = read_json(root / "manifest.json")
    if manifest["cohort_fingerprint"] != digest(
        {k: v for k, v in manifest.items() if k != "cohort_fingerprint"}
    ):
        raise ValueError("Dataset manifest fingerprint mismatch")
    for name, h in manifest["split_files"][split].items():
        if file_hash(root / split / name) != h:
            raise ValueError("Dataset split checksum mismatch")
    with (root / split / "samples.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    with (root / split / "labels.jsonl").open(encoding="utf-8") as stream:
        labels = [json.loads(line) for line in stream]
    if [r["id"] for r in rows] != [r["id"] for r in labels]:
        raise ValueError("Dataset ID/label alignment mismatch")
    if "selection" in manifest:
        # Bounded cohorts carry their own images. Absolute paths remain provenance on disk;
        # only the in-memory paths are relocated, preserving the cohort/checksums verbatim.
        for row in rows:
            relative = Path(row["image_relative"])
            image = safe_path(root / relative)
            if relative.is_absolute() or not image.is_relative_to(root):
                raise ValueError("Image path escape")
            row["image"] = str(image)
    return rows, labels, manifest
