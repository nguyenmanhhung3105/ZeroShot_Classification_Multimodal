"""Recompute two-task fixed-context explanations on previously native-encoded interventions."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pilot_evidence import offsets
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.dataset import read_split
from fakeddit_v3.evidence import explain
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_context import load_context_head


def run():
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    dataset = cfg["dataset"]
    dv = feature_block(dataset, Path(cfg["study"]) / "dev_cache", "dev")
    dv.pop("labels")
    rows, _, _ = read_split(dataset, "dev")
    byid = {r["id"]: r for r in rows}
    source = Path("results/explanations/refined_zero_v2/two_pairs_v1")
    verify_files(source)
    reviewed = {"8klg54": ("cutting euthanasia rates", []), "bi8yig": ("such people", ["no", "ussr"])}
    pool = sorted(
        [i for i, sid in enumerate(dv["ids"]) if sid not in reviewed],
        key=lambda i: digest(["fixed-context-evidence-v1", dv["ids"][i]]),
    )
    records = []
    with exclusive_output("results/explanations/contextual_zero/two_tasks_two_pairs_v2") as out:
        write_json(
            out / "plan.json",
            dict(
                version="fixed-context-intervention-v2",
                method_config="configs/fakeddit_v3/zero_context_candidate_v2.json",
                method_config_sha256=file_hash("configs/fakeddit_v3/zero_context_candidate_v2.json"),
                source_native_capture=str(source),
                context_fingerprint=dv["fingerprint"],
                contexts={
                    "2way": [dv["ids"][i] for i in pool[:149]],
                    "6way": [dv["ids"][i] for i in pool[:74]],
                },
                target_index=0,
                grouping_seed=11,
                max_classifier_updates=168,
                new_image_encodings=0,
                new_text_encodings=0,
                test_opened=False,
                warning="Two-case engineering replay; mixed live-feature/cache image-runtime parity is not established. No population faithfulness metric.",
            ),
        )
        for task in ["2way", "6way"]:
            head = load_context_head("configs/fakeddit_v3/zero_context_candidate_v2.json", task)
            ix = pool[: 149 if task == "2way" else 74]
            cv, ct = dv["v"][ix], dv["t"][ix]
            for sid, (phrase, protected) in reviewed.items():
                trace = read_json(source / f"{sid}_trace.json")
                with np.load(source / f"{sid}_features.npz") as f:
                    vf = f["image_features"][:, 0]
                    tf = f["title_features"][:, 0]
                calls = [0]

                def predictor(
                    image, text, *, trace=trace, vf=vf, tf=tf, head=head, cv=cv, ct=ct, calls=calls
                ):
                    key = digest([image.size, image.mode, hashlib.sha256(image.tobytes()).hexdigest()])
                    vi = trace["image_keys"].index(key)
                    ti = trace["texts"].index(text)
                    calls[0] += 1
                    result = head.predict_pair(vf[vi : vi + 1], tf[ti : ti + 1], cv, ct)
                    assert result["adaptation_status"] == "adapted"
                    return result

                row = byid[sid]
                results = []
                with Image.open(row["image"]) as image:
                    image.load()
                    for mode in ["mean", "blur"]:
                        result = explain(
                            predictor,
                            image,
                            row["text"],
                            "en",
                            spans=[offsets(row["text"], phrase)],
                            protected_spans=[offsets(row["text"], p) for p in protected],
                            budget=21,
                            seconds=180,
                            seed=11,
                            rules=dict(
                                version="fixed-context-local-audit-v1",
                                score_kind="fixed_rival_margin",
                                score_space="decision_score",
                                grid_size=2,
                                mask_mode=mode,
                                controls_per_intervention=3,
                                min_delta=0.01,
                                audit_passed=False,
                            ),
                        )
                        results.append(result)
                assert calls[0] == sum(r["evaluations"] for r in results)
                assert all(r["branch_contributions"] is None for r in results)
                record = dict(
                    task=task,
                    id=sid,
                    results=results,
                    classifier_batch_updates=calls[0],
                    context_samples=len(ix) + 1,
                    stable_candidate_pairs=sorted(
                        set.intersection(*[set(r["candidate_pairs"]) for r in results])
                    ),
                    evidence_status="insufficient",
                    reason_codes=["CONTEXT_EXPLANATION_RULES_NOT_VALIDATED"],
                    execution_mode="fresh_full_batch_classifier_on_captured_native_intervention_features",
                    test_opened=False,
                )
                write_json(out / f"{task}_{sid}.json", record)
                records.append({k: v for k, v in record.items() if k != "results"})
                print(task, sid, "updates", calls[0], "stable", record["stable_candidate_pairs"], flush=True)
        write_json(out / "report.json", dict(records=records, new_backbone_encodings=0, test_opened=False))
        seal_files(out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
