"""Replay fixed-margin interventions and audit random-control and fill sensitivity."""

import argparse
from pathlib import Path

import numpy as np

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json


def rank(values):
    values = np.asarray(values)
    return np.array(
        [(np.count_nonzero(values < x) + (np.count_nonzero(values == x) - 1) / 2) for x in values],
        dtype=float,
    )


def review(source, output):
    source = Path(source)
    verify_files(source)
    if (source / "failure.json").exists():
        raise ValueError("Incomplete pilot: inspect failure.json; no completed audit claimed")
    plan = read_json(source / "plan.json")
    if plan["test_opened"] is not False:
        raise ValueError("Only test-closed pilot supported")
    rows, checked = [], 0
    for sample_id in plan["ids"]:
        sample = read_json(source / f"{sample_id}.json")
        versions, fill_vectors = [], []
        target = sample["results"][0]["target"]
        rival = sample["results"][0]["rival"]
        for result in sample["results"]:
            if result["target"] != target or result["rival"] != rival:
                raise ValueError("Target/rival changed between interventions")
            records = result["interventions"]
            excess, signals, shifts = [], [], []
            for r in records:
                c, q = r["target"], r["rival"]
                before, after = np.asarray(r["logits_before"]), np.asarray(r["logits_after"])
                delta = (before[c] - before[q]) - (after[c] - after[q])
                if not np.isclose(delta, r["delta"], rtol=0, atol=1e-10):
                    raise ValueError("Margin replay mismatch")
                checked += 1
                shifts.append(float((before - after).mean()))
                if not r["control"]:
                    control = next(
                        (x for x in records if x["control"] and x["pair"] == r["pair"] and x.get("matched")),
                        None,
                    )
                    if control:
                        excess.append(r["delta"] - control["delta"])
                        signals.append(bool(r["delta"] > max(0.1, control["delta"])))
            vectors = [r["delta"] for r in records if r["kind"] == "image" and not r["control"]]
            if result["rules"]["grid_size"] == 4:
                fill_vectors.append(vectors)
            versions.append(
                dict(
                    rules=result["rules"],
                    status=result["evidence_status"],
                    calls=result["evaluations"],
                    controls_compared=len(excess),
                    candidate_pairs_above_control=int(sum(signals)),
                    mean_excess_margin=float(np.mean(excess)) if excess else None,
                    mean_common_logit_shift=float(np.mean(shifts)) if shifts else None,
                    reason_codes=result["evidence_reason_codes"],
                )
            )
        correlation = None
        if len(fill_vectors) == 2:
            a, b = rank(fill_vectors[0]), rank(fill_vectors[1])
            if a.std() > 0 and b.std() > 0:
                correlation = float(np.corrcoef(a, b)[0, 1])
        rows.append(
            dict(
                id=sample_id,
                target=target,
                rival=rival,
                configs=versions,
                mean_blur_rank_correlation=correlation,
                latency_seconds=sample["latency_seconds"],
            )
        )
    with exclusive_output(output) as stage:
        write_json(
            stage / "review.json",
            dict(
                samples=rows,
                interventions_replayed=checked,
                test_opened=False,
                audit_passed=False,
                reported_available_rate=float(
                    np.mean([c["status"] == "available" for row in rows for c in row["configs"]])
                ),
                deletion_insertion_curves="not_computed_in_this_micro_pilot",
                multi_seed_stability="not_computed_single_seed_only",
                conclusion="Engineering and perturbation audit only; no validated evidence coverage claim.",
            ),
        )
        seal_files(stage)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print("Interventions replayed:", review(args.source, args.output))
