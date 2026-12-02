"""Replay native intervention features through v3 and audit hub-candidate metrics."""

import base64
import hashlib
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from pilot_evidence import offsets
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import (
    LABELS,
    digest,
    exclusive_output,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.dataset import read_split
from fakeddit_v3.evidence import explain
from fakeddit_v3.refined_head import load_refined_head
from fakeddit_v3.workflow import feature_block


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    count = 0
    for name in ["hub_correction_v1", "hub_confirmation_v1"]:
        folder = root / name
        verify_files(folder)
        truth = read_json(folder / "truth.json")
        with np.load(folder / "scores.npz") as saved:
            for row in read_json(folder / "runs.json"):
                y = np.array(truth["labels2" if row["task"] == "2way" else "labels6"])
                pred = saved[row["key"]].argmax(1)
                for key, value in dict(
                    macro_f1=f1_score(y, pred, average="macro"),
                    accuracy=accuracy_score(y, pred),
                    recall=recall_score(y, pred, average=None),
                    confusion=confusion_matrix(y, pred),
                ).items():
                    np.testing.assert_allclose(value, row["metrics"][key], atol=1e-12)
                count += 1
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    dv = feature_block(cfg["dataset"], Path(cfg["study"]) / "dev_cache", "dev")
    v2 = load_refined_head("configs/fakeddit_v3/zero_candidate_v2.json", cfg["dataset"])
    head = load_refined_head("configs/fakeddit_v3/zero_candidate_v3.json", cfg["dataset"])
    actual = head.predict(dv["v"], dv["t"])["scores"]
    with np.load(root / "hub_confirmation_v1/scores.npz") as saved:
        np.testing.assert_allclose(actual, saved["full"], atol=1e-10)
    # No human labels, query batch adaptation or new encoding in the following replay.
    source = Path("results/explanations/refined_zero_v2/two_pairs_v1")
    verify_files(source)
    dataset_rows, _, _ = read_split(cfg["dataset"], "dev")
    rows = {r["id"]: r for r in dataset_rows}
    choices = {"8klg54": ("cutting euthanasia rates", []), "bi8yig": ("such people", ["no", "ussr"])}
    cards = []
    evidence_results = []
    native_replays = 0
    with exclusive_output("results/explanations/refined_zero_v3/two_pairs_replay_v1") as out:
        write_json(
            out / "plan.json",
            dict(
                execution_mode="fresh_classifier_on_captured_native_intervention_features",
                source=str(source),
                test_opened=False,
                new_backbone_encodings=0,
                scope="Two engineering examples; not explanation-accuracy estimate",
                image_runtime_parity_with_historical_cache=False,
            ),
        )
        for sid, (phrase, protected) in choices.items():
            row = rows[sid]
            trace = read_json(source / f"{sid}_trace.json")
            with np.load(source / f"{sid}_features.npz") as features:
                vf = features["image_features"][:, 0]
                tf = features["title_features"][:, 0]
            for call in trace["calls"]:
                np.testing.assert_allclose(
                    v2.predict(
                        vf[call["v_index"] : call["v_index"] + 1], tf[call["t_index"] : call["t_index"] + 1]
                    )["logits"][0],
                    call["logits"],
                    atol=1e-10,
                )
                native_replays += 1

            def predictor(image, text, *, trace=trace, vf=vf, tf=tf):
                key = digest([image.size, image.mode, hashlib.sha256(image.tobytes()).hexdigest()])
                vi = trace["image_keys"].index(key)
                ti = trace["texts"].index(text)
                result = head.predict(vf[vi : vi + 1], tf[ti : ti + 1])
                return {k: v[0] if isinstance(v, np.ndarray) else v for k, v in result.items()}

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
                        seconds=60,
                        seed=11,
                        rules=dict(
                            version="refined-intervention-v2-audit",
                            score_kind="fixed_rival_margin",
                            grid_size=2,
                            mask_mode=mode,
                            controls_per_intervention=3,
                            min_delta=0.01,
                            audit_passed=False,
                        ),
                    )
                    for record in result["interventions"]:
                        a, b = map(np.array, [record["logits_before"], record["logits_after"]])
                        target, rival = record["target"], record["rival"]
                        np.testing.assert_allclose(
                            record["delta"], a[target] - a[rival] - b[target] + b[rival], atol=1e-12
                        )
                    assert result["branch_contributions"] is None
                    results.append(result)
                image_rgb = image.convert("RGB")
                buffer = BytesIO()
                image_rgb.save(buffer, format="PNG")
                image_rgb.close()
                width, height = image.size
            stable = sorted(set.intersection(*[set(r["candidate_pairs"]) for r in results]))
            reasons = set(r for result in results for r in result["evidence_reason_codes"])
            reasons.add("RULES_NOT_VALIDATED_FOR_REFINED_CLASSIFIER")
            if not stable:
                reasons.add("MASK_INTERVENTION_INSTABILITY")
            entry = dict(
                id=sid,
                text=row["text"],
                results=results,
                evidence_status="insufficient",
                reason_codes=sorted(reasons),
                stable_candidate_pairs=stable,
            )
            evidence_results.append(entry)
            write_json(out / f"{sid}.json", entry)
            lines = []
            for result in results:
                for record in result["interventions"]:
                    if record["control"]:
                        continue
                    controls = [
                        c
                        for c in result["interventions"]
                        if c["control"] and c["pair"] == record["pair"] and c.get("matched")
                    ]
                    lines.append(
                        f"<tr><td>{escape(result['rules']['mask_mode'])}</td><td>{escape(record['pair'])}</td><td>{record['delta']:.4f}</td><td>{max((c['delta'] for c in controls), default=float('nan')):.4f}</td><td>{len(controls)}</td></tr>"
                    )
            grid = "".join(
                f'<rect x="{c * width / 2}" y="{r * height / 2}" width="{width / 2}" height="{height / 2}" fill="none" stroke="white" stroke-width="3"/><text x="{c * width / 2 + 10}" y="{r * height / 2 + 30}" fill="white" stroke="black" stroke-width=".3" font-size="24">image-{r}-{c}</text>'
                for r in range(2)
                for c in range(2)
            )
            uri = base64.b64encode(buffer.getvalue()).decode()
            cards.append(
                f'<article><h2>{escape(sid)} — {escape(LABELS[results[0]["target"]])}</h2><p>{escape(row["text"])}</p><p><strong>Chưa đủ bằng chứng giải thích.</strong> {escape(", ".join(sorted(reasons)))}</p><svg viewBox="0 0 {width} {height}" style="max-height:420px;width:100%"><image href="data:image/png;base64,{uri}" width="{width}" height="{height}"/>{grid}</svg><p>Lưới chỉ định vị can thiệp, không phải vùng giả mạo hoặc bằng chứng đã xác thực.</p><table><tr><th>Mask</th><th>Can thiệp</th><th>Giảm margin</th><th>Đối chứng lớn nhất</th><th>Số matched</th></tr>{"".join(lines)}</table></article>'
            )
        html = (
            '<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kiểm tra giải thích v3</title><style>body{font:16px system-ui;max-width:1000px;margin:30px auto;padding:0 16px;background:#f5f6f8;color:#17202a}article{background:white;padding:24px;margin:24px 0;border-radius:12px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style><h1>Giải thích bằng can thiệp — hai ví dụ kỹ thuật</h1><p>Fresh v3 classifier trên feature can thiệp đã mã hóa thật. Không dùng kết quả này làm metric chất lượng toàn dataset. Điểm không phải confidence đã hiệu chuẩn.</p>'
            + "".join(cards)
            + "</html>"
        )
        (out / "review.html").write_text(html, encoding="utf-8")
        write_json(
            out / "report.json",
            dict(
                metric_replays=count,
                native_classifier_replays=native_replays,
                samples=[{k: v for k, v in r.items() if k != "results"} for r in evidence_results],
                new_backbone_encodings=0,
                test_opened=False,
            ),
        )
        seal_files(out)
    print("Passed", count, "metrics and", native_replays, "native classifier-call replays", flush=True)
    for r in evidence_results:
        print(r["id"], r["stable_candidate_pairs"], r["reason_codes"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
