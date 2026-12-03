"""Quality-only audit; no model, no prediction or test metrics."""

import json
from collections import Counter
from pathlib import Path

from fakeddit_v3.common import file_hash, read_json, write_json
from fakeddit_v3.dataset import image_identity, word_count

roots = {
    "train": Path("data/sources/fakeddit_v3/balanced_ctx77_quality_v35_train_dev3000"),
    "dev": Path("data/sources/fakeddit_v3/balanced_ctx77_quality_v35_train_dev3000"),
    "test": Path("data/sources/fakeddit_v3/balanced500_ctx77_v32"),
}
report = {}
seen = {}
conflicts = []
for split, root in roots.items():
    manifest = read_json(root / "manifest.json")
    for name, h in manifest["split_files"][split].items():
        assert file_hash(root / split / name) == h
    with (root / split / "labels.jsonl").open() as f:
        labels = [json.loads(line) for line in f]
    counts = Counter()
    issues = []
    n = 0
    with (root / split / "samples.jsonl").open() as f:
        for n, line in enumerate(f, 1):
            r = json.loads(line)
            y = labels[n - 1]
            assert r["id"] == y["id"] and y["split"] == split
            counts[y["label"]] += 1
            if word_count(r["text"], "english_words_v2") < 5:
                issues.append(dict(id=r["id"], reason="TITLE_LT5_V2"))
            if r.get("context_token_count", 1000) > 77:
                issues.append(dict(id=r["id"], reason="CONTEXT_UNVERIFIED_OR_TOO_LONG"))
            path = root / r["image_relative"]
            try:
                identity = image_identity(path)
                assert all(r[k] == v for k, v in identity.items())
            except (OSError, ValueError, AssertionError):
                issues.append(dict(id=r["id"], reason="IMAGE_INVALID_OR_CHANGED"))
                continue
            for kind, value in [
                ("id", r["id"]),
                ("text", r["text"].casefold()),
                ("pixels", identity["pixel_sha256"]),
            ]:
                key = (kind, value)
                if key in seen:
                    conflicts.append(dict(kind=kind, first=seen[key], second=[split, r["id"]]))
                else:
                    seen[key] = [split, r["id"]]
    report[split] = dict(count=n, labels=dict(counts), issues=issues)
    print(split, n, "issues", len(issues), flush=True)
report["duplicates"] = conflicts
report["prediction_executed"] = False
out = Path("artifacts/fakeddit_v3/result_audits/final_split_quality")
out.mkdir(parents=True, exist_ok=True)
write_json(out / "report.json", report)
print("duplicate records", len(conflicts), flush=True)
