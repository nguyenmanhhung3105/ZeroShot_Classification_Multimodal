"""Explicit immutable replay lock; no test execution entry point."""

from .common import VERSION, digest, file_hash, safe_path, write_json

FIELDS = {"cohort", "support", "seeds", "preprocessing", "classifier", "calibration", "threshold"}


def seal(fields, artifacts, output):
    if not FIELDS <= fields.keys() or any(fields[k] is None or fields[k] == "" for k in FIELDS):
        raise ValueError("Incomplete protocol")
    if not artifacts:
        raise ValueError("Artifact checksums required")
    record = dict(
        version=VERSION,
        status="sealed",
        fields=fields,
        artifacts={str(safe_path(p)): file_hash(p) for p in artifacts},
    )
    record["fingerprint"] = digest(record)
    path = safe_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic creation, never replace another seal.
    with path.open("x", encoding="utf-8") as stream:
        import json

        stream.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def verify_lock(lock, *, base_dir=None):
    expected = lock.get("fingerprint")
    body = {k: v for k, v in lock.items() if k != "fingerprint"}
    if lock.get("status") != "sealed" or digest(body) != expected:
        raise ValueError("Protocol tampered/unsealed")
    for path, h in lock["artifacts"].items():
        if base_dir is not None:
            base = safe_path(base_dir)
            path = safe_path(base / path)
            if not path.is_relative_to(base):
                raise ValueError("Protocol artifact outside bundle")
        if file_hash(path) != h:
            raise ValueError("Protocol artifact modified")
    return True


def prepare(config, output):
    """Does not follow dataset/model/test paths. Execution is a separate command."""
    from .common import exclusive_output, seal_files

    if config.get("version") != VERSION:
        raise ValueError("Unknown method version")
    plan = dict(
        status="prepare_only",
        version=VERSION,
        config=config,
        test_access=False,
        weights_loaded=False,
        missing_before_real_execution=[
            "cohort audit",
            "runtime lock",
            "support IDs",
            "selected head",
            "calibration",
            "review threshold",
            "sealed artifacts",
        ],
    )
    with exclusive_output(output) as stage:
        write_json(stage / "plan.json", plan)
        seal_files(stage)
    return plan
