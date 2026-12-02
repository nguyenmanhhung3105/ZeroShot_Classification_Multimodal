"""Small end-to-end system verification. All generated samples and scores are fake."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from .calibration import calibrate
from .common import SEEDS, VERSION, seal_files, write_json
from .dataset import SOURCES, build_dataset, read_split
from .demo import InferenceService, replay
from .encoding import SyntheticEncoder, build_cache
from .evaluation import run_grid
from .models import load_head
from .protocol import prepare, seal
from .workflow import feature_block


def fixture(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    images = root / "images"
    images.mkdir()
    rng = np.random.default_rng(42)
    sources = {}
    for split, filename in SOURCES.items():
        sources[split] = str(root / filename)
        with (root / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "clean_title", "6_way_label"], delimiter="\t")
            writer.writeheader()
            for label in range(6):
                for i in range(20 if split == "dev" else 2):
                    key = f"{split}_{label}_{i}"
                    Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(
                        images / (key + ".jpg")
                    )
                    writer.writerow(
                        dict(
                            id=key,
                            clean_title=f"Synthetic image title with unique identifier {key}",
                            **{"6_way_label": label},
                        )
                    )
    return dict(
        cohort="fakeddit_min5words_v3",
        text_field="clean_title",
        min_words=5,
        word_rule="english_words_v1",
        image_pattern="{id}.jpg",
        image_root=str(images),
        sources=sources,
        synthetic=True,
    )


def smoke(output):
    import base64

    import torch

    torch.set_num_threads(1)
    # Reserve the run directory once. Each component publishes atomically beneath it.
    # Absolute provenance paths stay stable; NOTICE is written only after all phases pass.
    stage = Path(output).resolve()
    stage.mkdir(parents=True, exist_ok=False)
    config = fixture(stage / "fixtures")
    build_dataset(config, stage / "dataset")
    encoder = SyntheticEncoder()
    for split in ["train", "dev"]:
        rows, _, manifest = read_split(stage / "dataset", split)
        build_cache(encoder, rows, manifest["cohort"], stage / f"{split}_cache")
    train = feature_block(stage / "dataset", stage / "train_cache", "train")
    dev = feature_block(stage / "dataset", stage / "dev_cache", "dev", role="dev_model")
    training = dict(
        synthetic=True,
        quota=2,
        seeds=SEEDS,
        epochs=2,
        learning_rates=[0.001],
        weight_decays=[0.001],
        batch_size=64,
    )
    comparison = run_grid(train, dev, training, stage / "evaluation")
    # Seed 11 is a fixed representative for this system check, never a best-seed selection.
    selected = comparison["methods"][comparison["selected_method"]]["runs"][0]
    model = load_head(stage / "evaluation" / selected["artifact"])
    blocks = []
    for role in ["cal_fit", "cal_eval", "dev_review"]:
        block = feature_block(stage / "dataset", stage / "dev_cache", "dev", role=role)
        block["logits"] = model.predict(block["v"], block["t"])["logits"]
        blocks.append(block)
    calibrate(*blocks, stage / "calibration")
    prepare(dict(version=VERSION, synthetic=True), stage / "plan")
    fields = {
        k: "SYNTHETIC-SYSTEM-TEST-ONLY"
        for k in ["cohort", "support", "seeds", "preprocessing", "classifier", "calibration", "threshold"]
    }
    seal(fields, [stage / "evaluation/comparison.json"], stage / "protocol.json")
    service = InferenceService(synthetic=True)
    record = service.infer(
        dict(
            image=base64.b64encode((stage / "fixtures/images/train_0_0.jpg").read_bytes()).decode(),
            title="Đây là ảnh tổng hợp để kiểm thử hệ thống",
            language="vi",
            explain=True,
        )
    )
    write_json(stage / "result.json", record)
    write_json(stage / "replayed.json", replay(record))
    write_json(
        stage / "NOTICE.json",
        dict(
            execution_mode="synthetic_demo",
            scientific_results=False,
            warning="All cohorts, features, weights, logits and metrics in this directory are synthetic system tests.",
            real_test_opened=False,
            selected_method=comparison["selected_method"],
        ),
    )
    seal_files(stage)
    return dict(execution_mode="synthetic_demo", test_opened=False, status="system_smoke_complete")
