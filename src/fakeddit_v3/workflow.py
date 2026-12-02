"""Artifact wiring; split-specific readers never open real test files."""

import numpy as np

from .common import digest, file_hash, read_json, safe_path
from .dataset import read_split
from .encoding import load_cache
from .evaluation import partition_validate


def feature_block(dataset, cache_path, split, *, role=None, roles=None):
    rows, labels, manifest = read_split(dataset, split)
    identity = read_json(str(cache_path) + "/metadata.json")
    cache = load_cache(cache_path, identity["fingerprint"])
    if cache["ids"] != [r["id"] for r in rows]:
        raise ValueError("Cache/dataset ID mismatch")
    expected = [dict(id=r["id"], text=r["text"], image_sha256=r["image_sha256"]) for r in rows]
    if cache["metadata"]["ordered_inputs"] != expected:
        raise ValueError("Cache/dataset content mismatch")
    if cache["metadata"]["cohort"] != manifest["cohort"]:
        raise ValueError("Cache cohort mismatch")
    indices = list(range(len(rows)))
    if role:
        if roles is None and "validate_roles" in manifest:
            from pathlib import Path

            spec = manifest["validate_roles"]
            root = safe_path(dataset)
            path = safe_path(root / Path(spec["file"]))
            if not path.is_relative_to(root) or file_hash(path) != spec["sha256"]:
                raise ValueError("Frozen validate roles checksum mismatch")
            roles = read_json(path)
            if set(roles) != {r["id"] for r in rows} or not set(roles.values()) <= {
                "dev_model",
                "cal_fit",
                "cal_eval",
                "dev_review",
            }:
                raise ValueError("Frozen validate roles mismatch")
        roles = roles or partition_validate(
            [{**r, "label": y["label"]} for r, y in zip(rows, labels, strict=True)]
        )
        indices = [i for i, r in enumerate(rows) if roles[r["id"]] == role]
    return dict(
        ids=[rows[i]["id"] for i in indices],
        group_ids=[rows[i]["group_id"] for i in indices],
        labels=np.asarray([labels[i]["label"] for i in indices]),
        v=cache["v"][indices],
        t=cache["t"][indices],
        split=split,
        role=role,
        cohort=manifest["cohort_fingerprint"],
        fingerprint=cache["fingerprint"],
        backbone=digest(cache["metadata"]["encoder"]),
        synthetic=manifest["synthetic"],
    )
