"""Collect bounded intermediate features using existing MetaCLIP2 assets; no fitting."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fakeddit_v3.common import digest, file_hash, read_json, safe_path, seal_files, verify_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder, load_cache
from fakeddit_v3.token_features import extract_text_tokens, extract_tokens


def execute(config_path, output, device, resume=False):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    prepared = Path(cfg["prepared"])
    verify_files(prepared)
    packet = read_json(prepared / "inputs.json")
    parent = read_json(prepared / "plan.json")
    if (
        cfg["test_enabled"] is not False
        or len(packet) != cfg["expected_samples"]
        or parent["test_opened"] is not False
    ):
        raise ValueError("Bounded3268-input, test-closed packet required")
    out = safe_path(output)
    identity = digest(dict(config=cfg, packet_sha256=file_hash(prepared / "inputs.json")))
    if out.exists():
        if not resume:
            raise FileExistsError(out)
        if (out / "SUPERSEDED.json").exists():
            raise ValueError("Superseded incomplete token cache cannot be resumed; use its recorded replacement")
        progress = read_json(out / "progress.json")
        if progress["identity"] != identity or progress["complete"]:
            raise ValueError("Cannot resume changed/completed token cache")
    else:
        if resume:
            raise FileNotFoundError(out)
        out.mkdir(parents=True)
        progress = dict(
            identity=identity,
            completed=0,
            complete=False,
            global_image_error=0.0,
            global_title_error=0.0,
            token_positions=[],
        )
        write_json(out / "progress.json", progress)
    torch.set_num_threads(4)
    start = time.perf_counter()
    try:
        encoder = MetaCLIPEncoder(read_json(cfg["runtime"]), device=device)
        encoder_identity = digest(encoder.metadata)
        if progress.get("encoder_identity", encoder_identity) != encoder_identity:
            raise ValueError("Token-cache encoder changed during resume")
        progress["encoder_identity"] = encoder_identity
        inputs = {}
        for split in ["train", "dev"]:
            root = Path(ref["study"]) / (split + "_cache")
            meta = read_json(root / "metadata.json")
            cache = load_cache(root, meta["fingerprint"])
            inputs.update(
                {
                    k: (cache["v"][i], cache["t"][i], cache["metadata"]["ordered_inputs"][i])
                    for i, k in enumerate(cache["ids"])
                }
            )
        for row in packet:
            if inputs[row["id"]][2] != {k: row[k] for k in ["id", "text", "image_sha256"]}:
                raise ValueError("Token/global cache original-input mismatch")
        shape = (len(packet), 16, 1024)
        mode = "r+" if (out / "image_tokens.npy").exists() else "w+"
        image = np.lib.format.open_memmap(out / "image_tokens.npy", mode=mode, dtype=np.float16, shape=shape)
        text = np.lib.format.open_memmap(out / "text_tokens.npy", mode=mode, dtype=np.float16, shape=shape)
        mask = np.lib.format.open_memmap(
            out / "text_mask.npy", mode=mode, dtype=bool, shape=(len(packet), 16)
        )
        canonical = cfg.get("reference_parity_policy") == "record_drift_and_store_native_forward"
        if canonical:
            global_v = np.lib.format.open_memmap(
                out / "global_image.npy", mode=mode, dtype=np.float32, shape=(len(packet), 1024)
            )
            global_t = np.lib.format.open_memmap(
                out / "global_title.npy", mode=mode, dtype=np.float32, shape=(len(packet), 1024)
            )
        progress.setdefault("reference_drift", [])
        for offset in range(progress["completed"], len(packet), cfg["batch_size"]):
            rows = packet[offset : offset + cfg["batch_size"]]
            images = []
            try:
                for row in rows:
                    if file_hash(row["image"]) != row["image_sha256"]:
                        raise ValueError("Token-input image hash changed")
                    with Image.open(row["image"]) as source:
                        images.append(source.copy())
                local = extract_tokens(encoder, images, [r["text"] for r in rows])
            finally:
                for source in images:
                    source.close()
            expected_v = np.stack([inputs[r["id"]][0] for r in rows])
            expected_t = np.stack([inputs[r["id"]][1] for r in rows])
            ve = float(np.abs(local["v"] - expected_v).max())
            te = float(np.abs(local["t"] - expected_t).max())
            if max(ve, te) > cfg["maximum_global_feature_error"] and not canonical:
                raise ValueError("Intermediate extraction no longer matches native global features")
            if canonical:
                global_v[offset : offset + len(rows)] = local["v"]
                global_t[offset : offset + len(rows)] = local["t"]
                for j, row in enumerate(rows):
                    e = float(np.abs(local["v"][j] - expected_v[j]).max())
                    f = float(np.abs(local["t"][j] - expected_t[j]).max())
                    if max(e, f) > cfg["maximum_global_feature_error"]:
                        progress["reference_drift"].append(
                            dict(
                                id=row["id"],
                                image_max_error=e,
                                title_max_error=f,
                                image_cosine=float(local["v"][j] @ expected_v[j]),
                                action="native_global_and_local_kept_no_sample_replacement",
                            )
                        )
            end = offset + len(rows)
            image[offset:end] = local["image_tokens"]
            text[offset:end] = local["text_tokens"]
            mask[offset:end] = local["text_mask"]
            progress["completed"] = end
            progress["global_image_error"] = max(progress["global_image_error"], ve)
            progress["global_title_error"] = max(progress["global_title_error"], te)
            progress["token_positions"].extend(local["token_positions"])
            if end % 64 == 0 or end == len(packet):
                image.flush()
                text.flush()
                mask.flush()
                if canonical:
                    global_v.flush()
                    global_t.flush()
                write_json(out / "progress.next.json", progress)
                os.replace(out / "progress.next.json", out / "progress.json")
                print(
                    "Token cache",
                    end,
                    "/",
                    len(packet),
                    "seconds",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
        if cfg.get("cache_prompt_tokens"):
            bank = read_json(Path(ref["study"]) / "bank.json")
            texts = [p[k] for c in bank["classes"] for p in c["pairs"] for k in ["image", "title"]]
            prompt_parts = [
                extract_text_tokens(encoder, texts[i : i + cfg["batch_size"]])
                for i in range(0, len(texts), cfg["batch_size"])
            ]
            np.save(out / "prompt_tokens.npy", np.concatenate([p["text_tokens"] for p in prompt_parts]))
            np.save(out / "prompt_mask.npy", np.concatenate([p["text_mask"] for p in prompt_parts]))
            np.save(out / "prompt_global.npy", np.concatenate([p["t"] for p in prompt_parts]))
            write_json(out / "prompt_bank.json", bank)
        progress["complete"] = True
        write_json(out / "progress.json", progress)
        write_json(
            out / "metadata.json",
            dict(
                config=cfg,
                identity=identity,
                fingerprint=digest(
                    dict(
                        config=cfg,
                        encoder=encoder.metadata,
                        ordered_inputs=[{k: r[k] for k in ["id", "text", "image_sha256"]} for r in packet],
                        cohort=parent["cohort"],
                    )
                ),
                encoder=encoder.metadata,
                ids=[r["id"] for r in packet],
                ordered_inputs=[{k: r[k] for k in ["id", "text", "image_sha256"]} for r in packet],
                cohort=parent["cohort"],
                labels_encoded=False,
                test_opened=False,
                global_image_error=progress["global_image_error"],
                global_title_error=progress["global_title_error"],
                reference_drift=progress["reference_drift"],
                global_local_same_forward=canonical,
                execution_seconds=time.perf_counter() - start,
                source={
                    str(p): file_hash(p)
                    for p in [Path(__file__), Path("src/fakeddit_v3/token_features.py"), Path(config_path)]
                },
            ),
        )
        seal_files(out)
        print("Frozen native token cache complete; no training/test", flush=True)
    except BaseException as error:
        write_json(
            out / "failure.json",
            dict(
                type=type(error).__name__,
                message=str(error),
                completed=progress["completed"],
                test_opened=False,
            ),
        )
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/token_relation_v1.json")
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    execute(a.config, a.output, a.device, a.resume)
