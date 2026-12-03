"""Export six class examples and two native binary records from saved dev logits."""

import base64
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from fakeddit_v3.common import LABELS, digest
from fakeddit_v3.output import prediction_record

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "results/final_evaluation/metaclip2_worldwide/train3000_dev3000_test3000/2026-12-02T164324.080402_0000/results/final9000"
)
DATA = ROOT / "data/sources/fakeddit_v3/balanced_ctx77_quality_v36_final9000"
OUT = ROOT / "docs/demo_samples"


def main():
    checksums = json.loads((SOURCE / "checksums.json").read_text())
    for name in ["dev_logits.npz", "dev_truth.json"]:
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == checksums[name]
    truth = json.loads((SOURCE / "dev_truth.json").read_text())
    labels = np.asarray(truth["labels"])
    with np.load(SOURCE / "dev_logits.npz", allow_pickle=False) as archive:
        logits = archive["zero_shot_6way_11"].copy()
        binary_logits = archive["zero_shot_2way_11"].copy()
        correct = np.logical_and.reduce(
            [archive[f"zero_shot_6way_{seed}"].argmax(1) == labels for seed in [11, 23, 37, 53, 71]]
        )
    # Choose distinct classes and high margins, deterministically. No changes to model or labels.
    margins = np.sort(logits, axis=1)[:, -1] - np.sort(logits, axis=1)[:, -2]
    # Visually reviewed, non-graphic examples; keep the original title and label.
    reviewed = {3: "82le63", 4: "cq1fpso"}
    chosen = []
    for label in range(6):
        if label in reviewed:
            index = truth["ids"].index(reviewed[label])
            assert correct[index] and labels[index] == label
        else:
            index = max(np.flatnonzero(correct & (labels == label)), key=lambda i: margins[i])
        chosen.append(index)
    wanted = {truth["ids"][i]: i for i in chosen}
    rows = {}
    with (DATA / "dev/samples.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in wanted:
                rows[row["id"]] = row
            if len(rows) == len(chosen):
                break
    OUT.mkdir(parents=True, exist_ok=True)
    samples = []
    sheet = Image.new("RGB", (1200, 260), "white")
    draw = ImageDraw.Draw(sheet)
    for number, i in enumerate(chosen, 1):
        sample_id = truth["ids"][i]
        row = rows[sample_id]
        image = Path(row["image"])
        raw = image.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["image_sha256"]
        filename = f"{number:02}_{sample_id}.jpg"
        shutil.copyfile(image, OUT / filename)
        with Image.open(image) as source:
            upright = ImageOps.exif_transpose(source).convert("RGB")
            import io

            display = io.BytesIO()
            upright.save(display, format="PNG")
            thumbnail = ImageOps.contain(upright, (190, 210))
            sheet.paste(thumbnail, ((number - 1) * 200, 0))
            draw.text(((number - 1) * 200, 220), f"{number} {sample_id} / {labels[i]}", fill="black")
        record = prediction_record(
            logits[i],
            language="en",
            task="6way",
            execution_mode="saved_result",
            method_version="final9000_zero_shot_6way_seed11",
            metadata={
                "source_execution_mode": "live_inference",
                "title": row["text"],
                "image_sha256": row["image_sha256"],
                "text_sha256": digest(row["text"]),
                "image_size": list(upright.size),
                "display_image": "data:image/png;base64," + base64.b64encode(display.getvalue()).decode(),
                "sample_id": sample_id,
                "source_split": "dev",
                "source_logits": str((SOURCE / "dev_logits.npz").relative_to(ROOT)),
                "source_logits_sha256": hashlib.sha256((SOURCE / "dev_logits.npz").read_bytes()).hexdigest(),
                "source_array": "zero_shot_6way_11",
                "ground_truth": int(labels[i]),
                "correct_across_grouping_seeds": [11, 23, 37, 53, 71],
                "notice": "Curated correct saved dev prediction. Replay only; not fresh inference or an unbiased evaluation.",
            },
        )
        (OUT / f"{number:02}_{sample_id}.txt").write_text(row["text"] + "\n")
        (OUT / f"{number:02}_{sample_id}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
        samples.append(
            {
                "id": sample_id,
                "title": row["text"],
                "label": LABELS[int(labels[i])],
                "image": filename,
                "image_base64": base64.b64encode(raw).decode(),
                "record": record,
            }
        )
    binary_samples = []
    for six_way_label in [0, 4]:
        index = chosen[six_way_label]
        binary_label = int(labels[index] != 0)
        sample = samples[six_way_label]
        assert int(binary_logits[index].argmax()) == binary_label
        record = prediction_record(
            binary_logits[index],
            language="en",
            task="2way",
            execution_mode="saved_result",
            method_version="final9000_zero_shot_2way_seed11",
            metadata={
                **sample["record"]["metadata"],
                "source_array": "zero_shot_2way_11",
                "ground_truth": binary_label,
                "source_six_way_label": int(labels[index]),
                "correct_across_grouping_seeds": [
                    seed for seed in [11, 23, 37, 53, 71]
                    if _binary_prediction(SOURCE, seed, index) == binary_label
                ],
            },
        )
        binary_sample = {**sample, "label": "Real" if binary_label == 0 else "Fake", "record": record}
        binary_samples.append(binary_sample)
        (OUT / f"binary_{sample['id']}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
    (ROOT / "src/fakeddit_v3/web/demo-cases.json").write_text(
        json.dumps({"mode": "saved_examples", "samples": samples, "binary_samples": binary_samples},
                   ensure_ascii=False) + "\n"
    )
    sheet.save("/tmp/web-demo-contact.jpg")
    (OUT / "README.md").write_text(
        "# Mẫu chạy thử hai task\n\n6-way: sáu mẫu, mỗi lớp một mẫu. 2-way: hai mẫu Real/Fake với logits binary độc lập, không gộp kết quả 6-way. Nguồn là kết quả zero-shot final runner trên dev, seed grouping 11. Mẫu được chọn có chủ đích, không đại diện accuracy toàn bộ.\n\nMỗi mẫu có JPG, tiêu đề TXT và kết quả JSON để mở qua Lịch sử. Chế độ `--demo-cases` chỉ replay đúng cặp ảnh/tiêu đề/task đã lưu; ảnh hoặc chữ thay đổi sẽ không có dự đoán mới.\n\n"
        + "\n".join(
            f"{n}. **{s['id']} · {s['label']}** — `{s['image']}`\n\n   {s['title']}\n"
            for n, s in enumerate(samples, 1)
        )
    )
    print([(s["id"], s["label"], s["title"]) for s in samples])


def _binary_prediction(source, seed, index):
    with np.load(source / "dev_logits.npz", allow_pickle=False) as archive:
        return int(archive[f"zero_shot_2way_{seed}"][index].argmax())


if __name__ == "__main__":
    main()
