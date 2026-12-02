"""Content identities and exclusive artifact publication."""

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

VERSION = "fakeddit-v3.0-draft1"
LABELS = [
    "True",
    "Satire/Parody",
    "False Connection",
    "Imposter Content",
    "Manipulated Content",
    "Misleading Content",
]
SEEDS = [11, 23, 37, 53, 71]


def safe_path(value):
    path = Path(value).expanduser().resolve()
    if {"dataraw", "data_process"} & set(path.parts):
        raise ValueError("Restricted data path")
    return path


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with safe_path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(safe_path(path).read_text(encoding="utf-8"))


@contextmanager
def exclusive_output(value):
    """Reserve destination first; never overwrite, even with concurrent writers."""
    target = safe_path(value)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        yield staging
        # Target is an empty reservation owned by this invocation.
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        target.rmdir()
        raise


def seal_files(folder):
    files = {
        str(p.relative_to(folder)): file_hash(p)
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file() and p.name != "checksums.json"
    }
    write_json(Path(folder) / "checksums.json", files)


def verify_files(folder):
    folder = safe_path(folder)
    for name, checksum in read_json(folder / "checksums.json").items():
        path = safe_path(folder / name)
        if not path.is_relative_to(folder) or file_hash(path) != checksum:
            raise ValueError("Artifact checksum mismatch")
