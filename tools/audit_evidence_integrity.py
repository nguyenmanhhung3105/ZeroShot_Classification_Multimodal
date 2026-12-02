"""Read saved explanation traces only; no encoder, raw data or label access."""

from pathlib import Path

import numpy as np

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json


def audit(source):
    source = Path(source)
    verify_files(source)
    plan = read_json(source / "plan.json")
    if plan.get("test_opened") is not False:
        raise ValueError("Only test-closed artifacts allowed")
    rows = []
    ids = plan.get("ids")
    if ids is None:
        ids = [row["id"] for row in read_json(source / "report.json")["samples"]]
    for sid in ids:
        sample = read_json(source / f"{sid}.json")
        checked = 0
        duplicates = 0
        maximum = 0.0
        available = 0
        for result in sample["results"]:
            available += result["evidence_status"] == "available"
            for item in result["interventions"]:
                c, q = result["target"], result.get("rival")
                assert item["target"] == c and item.get("rival") == q
                values = []
                for when in ["before", "after"]:
                    z = np.asarray(item[f"logits_{when}"], float)
                    v = np.asarray(item.get(f"score_values_{when}", z), float)
                    assert v.shape == z.shape and np.isfinite([v, z]).all()
                    values.append(float(v[c] - v[q]) if q is not None else float(v[c]))
                    assert abs(values[-1] - item[when]) < 1e-7
                error = abs(values[0] - values[1] - item["delta"])
                maximum = max(maximum, error)
                assert error < 1e-7
                expected = (
                    "decrease" if item["delta"] > 0 else "increase" if item["delta"] < 0 else "unchanged"
                )
                assert item["direction"] == expected
                if item["kind"] == "text":
                    assert sample["text"][item["start"] : item["end"]] == item["text"]
                elif item["control"]:
                    main = next(
                        x for x in result["interventions"] if x["pair"] == item["pair"] and not x["control"]
                    )
                    assert item["x2"] - item["x1"] == main["x2"] - main["x1"]
                    assert item["y2"] - item["y1"] == main["y2"] - main["y1"]
                    duplicates += (item["x1"], item["y1"]) == (main["x1"], main["y1"])
                checked += 1
        rows.append(
            dict(
                id=sid,
                interventions=checked,
                max_score_error=maximum,
                identical_image_controls=duplicates,
                available_variants=available,
            )
        )
    return dict(
        source=str(source),
        samples=rows,
        interventions=sum(r["interventions"] for r in rows),
        note="Saved arithmetic/offset replay only. No native inference or new evidence-validity claim.",
    )


def main():
    sources = [
        "results/explanations/refined_zero_v3/two_pairs_replay_v1",
        "artifacts/fakeddit_v3/diagnostics/evidence_micro_v3",
    ]
    report = dict(
        synthetic_test_module="tests.test_evidence_integrity",
        test_opened=False,
        new_backbone_encodings=0,
        sources=[audit(p) for p in sources],
    )
    with exclusive_output("artifacts/fakeddit_v3/result_audits/evidence_integrity_v1") as out:
        write_json(out / "report.json", report)
        seal_files(out)
    print(report)


if __name__ == "__main__":
    main()
