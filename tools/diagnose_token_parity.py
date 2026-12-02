"""Discriminate hook side effects from CPU/MPS/source-cache numerical differences."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder, load_cache, unit
from fakeddit_v3.token_features import extract_tokens


def execute(failed, output):
    cfg = read_json("configs/fakeddit_v3/token_relation_v1.json")
    ref = read_json(cfg["reference_config"])
    failed = Path(failed)
    offset = read_json(failed / "failure.json")["completed"]
    packet = read_json(Path(cfg["prepared"]) / "inputs.json")[offset : offset + cfg["batch_size"]]
    expected = {}
    sources = {}
    for split in ["train", "dev"]:
        path = Path(ref["study"]) / (split + "_cache")
        meta = read_json(path / "metadata.json")
        block = load_cache(path, meta["fingerprint"])
        expected.update({key: (block["v"][i], block["t"][i]) for i, key in enumerate(block["ids"])})
        sources[split] = meta["identity"]["encoder"]
    torch.set_num_threads(4)
    encoder = MetaCLIPEncoder(read_json(cfg["runtime"]), device="mps")
    images = []
    try:
        for row in packet:
            if file_hash(row["image"]) != row["image_sha256"]:
                raise ValueError("Image content changed")
            with Image.open(row["image"]) as im:
                images.append(im.copy())
        titles = [r["text"] for r in packet]
        native = encoder.encode_images(images)
        hooked = extract_tokens(encoder, images, titles)["v"]
        after = encoder.encode_images(images)
        encoder.model.to("cpu")
        encoder.device = "cpu"
        cpu = encoder.encode_images(images)
        old = np.stack([expected[r["id"]][0] for r in packet])
        values = dict(old=old, native_mps=native, hooked_mps=hooked, after_hooks_mps=after, native_cpu=cpu)
        rows = []
        for i, r in enumerate(packet):
            rows.append(
                dict(
                    id=r["id"],
                    native_mps_vs_old_max=float(np.abs(native[i] - old[i]).max()),
                    hook_vs_native_max=float(np.abs(hooked[i] - native[i]).max()),
                    after_vs_native_max=float(np.abs(after[i] - native[i]).max()),
                    cpu_vs_old_max=float(np.abs(cpu[i] - old[i]).max()),
                    cpu_vs_mps_max=float(np.abs(cpu[i] - native[i]).max()),
                    mps_old_cosine=float(native[i] @ old[i]),
                    cpu_old_cosine=float(cpu[i] @ old[i]),
                )
            )
        with exclusive_output(output) as out:
            write_json(
                out / "report.json",
                dict(
                    failed_source=str(failed),
                    offset=offset,
                    rows=rows,
                    source_encoders=sources,
                    current_runtime=read_json(cfg["runtime"]),
                    test_opened=False,
                    labels_used=False,
                    code_sha256=file_hash(Path(__file__)),
                ),
            )
            np.savez_compressed(out / "vectors.npz", **values)
            seal_files(out)
        print(rows, flush=True)
    finally:
        for im in images:
            im.close()


def resize_order(cache, output):
    """Bounded counterfactual: explicit separable resize order, without changing Pillow."""
    cache = Path(cache)
    meta = read_json(cache / "metadata.json")
    ids = {r["id"] for r in meta["reference_drift"]}
    cfg = meta["config"]
    ref = read_json(cfg["reference_config"])
    packet = [r for r in read_json(Path(cfg["prepared"]) / "inputs.json") if r["id"] in ids]
    if len(packet) != len(ids) or len(packet) > 16:
        raise ValueError("Only the bounded recorded discrepancy IDs may be examined")
    expected = {}
    for split in ["train", "dev"]:
        folder = Path(ref["study"]) / (split + "_cache")
        block = load_cache(folder, read_json(folder / "metadata.json")["fingerprint"])
        expected.update({key: block["v"][i] for i, key in enumerate(block["ids"]) if key in ids})
    torch.set_num_threads(4)
    print("Load frozen CPU model for resize-order diagnosis", len(packet), "images", flush=True)
    encoder = MetaCLIPEncoder(read_json(cfg["runtime"]), device="cpu")
    batches = {"horizontal_first": [], "vertical_first": []}
    details = []
    for row in packet:
        if file_hash(row["image"]) != row["image_sha256"]:
            raise ValueError("Diagnostic image hash mismatch")
        with Image.open(row["image"]) as original:
            rgb = ImageOps.exif_transpose(original).convert("RGB")
        resized = encoder.preprocess.transforms[0](rgb)
        width, height = resized.size
        horizontal = rgb.resize((width, rgb.height), Image.Resampling.BICUBIC).resize(
            (width, height), Image.Resampling.BICUBIC
        )
        vertical = rgb.resize((rgb.width, height), Image.Resampling.BICUBIC).resize(
            (width, height), Image.Resampling.BICUBIC
        )
        np.testing.assert_array_equal(np.asarray(resized), np.asarray(horizontal))
        details.append(
            dict(
                id=row["id"],
                original_size=list(rgb.size),
                resized_size=list(resized.size),
                pillow13_vertical_first=bool(
                    rgb.height - height > 0 and rgb.height - height > 2 * (rgb.width - width)
                ),
                altered_channel_values=int(np.count_nonzero(np.asarray(horizontal) != np.asarray(vertical))),
            )
        )
        for name, value in [("horizontal_first", horizontal), ("vertical_first", vertical)]:
            for transform in encoder.preprocess.transforms[1:]:
                value = transform(value)
            batches[name].append(value)
        rgb.close()
        resized.close()
        horizontal.close()
        vertical.close()
    features = {"old_cache": np.stack([expected[r["id"]] for r in packet])}
    with torch.inference_mode():
        for name, batch in batches.items():
            features[name] = unit(encoder.model.encode_image(torch.stack(batch)).float().numpy())
    for i, row in enumerate(details):
        for name in batches:
            row[name + "_old_max_error"] = float(np.abs(features[name][i] - features["old_cache"][i]).max())
        print(row, flush=True)
    with exclusive_output(output) as out:
        write_json(
            out / "report.json",
            dict(
                rows=details,
                cache=str(cache),
                labels_used=False,
                test_opened=False,
                model_device="cpu",
                code_sha256=file_hash(Path(__file__)),
                source="https://raw.githubusercontent.com/python-pillow/Pillow/13.0.0/src/libImaging/Resample.c",
                note="Explicit1D separable passes reproduce the documented order change; no Pillow install, environment edit or production transform change.",
            ),
        )
        np.savez_compressed(out / "vectors.npz", **features)
        seal_files(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--failed")
    group.add_argument("--resize-order-cache")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if a.resize_order_cache:
        resize_order(a.resize_order_cache, a.output)
    else:
        execute(a.failed, a.output)
