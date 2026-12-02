"""Two reviewed prepared pairs, bounded native v2 occlusion; no test or downloads."""

import hashlib
import time

import numpy as np
import torch
from PIL import Image
from pilot_evidence import offsets

from fakeddit_v3.common import digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.dataset import read_split
from fakeddit_v3.encoding import MetaCLIPEncoder
from fakeddit_v3.evidence import explain
from fakeddit_v3.refined_head import load_refined_head


def run():
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    rows, _, manifest = read_split(cfg["dataset"], "dev")
    selected = {"8klg54": ("cutting euthanasia rates", []), "bi8yig": ("such people", ["no", "ussr"])}
    chosen = [r for r in rows if r["id"] in selected]
    assert len(chosen) == 2
    with exclusive_output("results/explanations/refined_zero_v2/two_pairs_v1") as out:
        write_json(
            out / "plan.json",
            dict(
                ids=list(selected),
                cohort=manifest["cohort_fingerprint"],
                sample_count=2,
                max_classifier_calls=84,
                max_unique_image_encodings=66,
                controls_per_intervention=3,
                grid=2,
                mask_modes=["mean", "blur"],
                score="fixed_initial_target_rival_log_score_margin",
                test_opened=False,
                rules_audit_passed=False,
                warning="Bounded engineering pilot, not explanation accuracy or class performance estimate.",
                source_sha256=file_hash(__file__),
            ),
        )
        print("Load pinned v2 head and local frozen encoder for two pairs", flush=True)
        head = load_refined_head("configs/fakeddit_v3/zero_candidate_v2.json", cfg["dataset"])
        encoder = MetaCLIPEncoder(read_json("artifacts/fakeddit_v3/assets/runtime-lock.json"), device="cpu")
        report = []
        for row in chosen:
            image_features, text_features = {}, {}
            classifier_calls = [0]
            trace = []

            def predictor(
                image,
                text,
                *,
                classifier_calls=classifier_calls,
                image_features=image_features,
                text_features=text_features,
                trace=trace,
            ):
                classifier_calls[0] += 1
                key = digest([image.size, image.mode, hashlib.sha256(image.tobytes()).hexdigest()])
                if key not in image_features:
                    image_features[key] = encoder.encode_images([image])
                if text not in text_features:
                    text_features[text] = encoder.encode_texts([text])
                result = head.predict(image_features[key], text_features[text])
                trace.append(
                    dict(
                        v_index=list(image_features).index(key),
                        t_index=list(text_features).index(text),
                        logits=result["logits"][0].tolist(),
                    )
                )
                return {k: v[0] if isinstance(v, np.ndarray) else v for k, v in result.items()}

            phrase, protected = selected[row["id"]]
            spans = [offsets(row["text"], phrase)]
            protected = [offsets(row["text"], p) for p in protected]
            results = []
            started = time.perf_counter()
            with Image.open(row["image"]) as image:
                image.load()
                for mode in ["mean", "blur"]:
                    result = explain(
                        predictor,
                        image,
                        row["text"],
                        "en",
                        spans=spans,
                        protected_spans=protected,
                        budget=21,
                        seconds=180,
                        seed=11,
                        rules=dict(
                            version="refined-intervention-pilot-v1",
                            score_kind="fixed_rival_margin",
                            grid_size=2,
                            mask_mode=mode,
                            controls_per_intervention=3,
                            min_delta=0.01,
                            audit_passed=False,
                        ),
                    )
                    results.append(result)
                    print(
                        row["id"],
                        mode,
                        result["evaluations"],
                        result["candidate_pairs"],
                        result["evidence_status"],
                        flush=True,
                    )
            stable = sorted(set.intersection(*[set(r["candidate_pairs"]) for r in results]))
            entry = dict(
                id=row["id"],
                text=row["text"],
                results=results,
                stable_candidate_pairs=stable,
                latency_seconds=time.perf_counter() - started,
                classifier_calls=classifier_calls[0],
                unique_images=len(image_features),
                unique_titles=len(text_features),
                evidence_status="insufficient",
                reason="RULES_NOT_VALIDATED_FOR_REFINED_CLASSIFIER",
                method="six_way_refined_zero_v2",
                test_opened=False,
            )
            write_json(out / f"{row['id']}.json", entry)
            write_json(
                out / f"{row['id']}_trace.json",
                dict(calls=trace, image_keys=list(image_features), texts=list(text_features)),
            )
            # Intermediate intervention features support audit without rerunning the backbone.
            np.savez_compressed(
                out / f"{row['id']}_features.npz",
                image_features=np.stack(list(image_features.values())),
                title_features=np.stack(list(text_features.values())),
            )
            report.append({k: v for k, v in entry.items() if k not in ["results", "text"]})
        write_json(out / "report.json", dict(samples=report, test_opened=False, not_a_quality_benchmark=True))
        seal_files(out)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
