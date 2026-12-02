"""Recompute group-disjoint validate roles for a versioned 3k dev cohort."""

from collections import Counter
from pathlib import Path

from fakeddit_v3.common import digest, file_hash, read_json, seal_files, write_json
from fakeddit_v3.dataset import read_split
from fakeddit_v3.evaluation import partition_validate

root = Path("data/sources/fakeddit_v3/balanced_ctx77_quality_v34_dev3000")
rows, labels, manifest = read_split(root, "dev")
roles = partition_validate([{**r, "label": y["label"]} for r, y in zip(rows, labels, strict=True)])
assert len(roles) == 3000 and set(roles) == {r["id"] for r in rows}
for role in ["dev_model", "cal_fit", "cal_eval", "dev_review"]:
    selected = [r for r in rows if roles[r["id"]] == role]
    assert len({r["group_id"] for r in selected}) == len(selected)
counts = {
    role: dict(Counter(str(y["label"]) for r, y in zip(rows, labels, strict=True) if roles[r["id"]] == role))
    for role in ["dev_model", "cal_fit", "cal_eval", "dev_review"]
}
write_json(root / "validate_roles.json", roles)
manifest["validate_roles"] = {
    "file": "validate_roles.json",
    "sha256": file_hash(root / "validate_roles.json"),
}
manifest.pop("cohort_fingerprint")
manifest["role_counts"] = counts
manifest["cohort_fingerprint"] = digest(manifest)
write_json(root / "manifest.json", manifest)
write_json(
    root / "audit.json",
    dict(
        **read_json(root / "audit.json"),
        role_counts=counts,
        roles_recomputed_with_grouping=True,
        role_seed=20261129,
    ),
)
seal_files(root)
print("ROLE COUNTS", counts)
print("FINGERPRINT", manifest["cohort_fingerprint"])
