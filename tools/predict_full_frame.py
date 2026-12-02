"""Single image/title inference for the versioned full-frame zero-shot candidate."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from fakeddit_v3.common import exclusive_output, file_hash, read_json, safe_path, seal_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder
from fakeddit_v3.views import predict_full_frame
from fakeddit_v3.zeroshot import load_prototypes

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--language", default="und")
    parser.add_argument("--runtime", default="artifacts/fakeddit_v3/assets/runtime-lock.json")
    parser.add_argument("--study", default="artifacts/fakeddit_v3/studies/20261130T153245Z_fakeddit_zs_v3")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with exclusive_output(args.output) as out:
        torch.set_num_threads(4)
        study = safe_path(args.study)
        prototypes = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
        encoder = MetaCLIPEncoder(read_json(args.runtime), device="cpu")
        image_path = safe_path(args.image)
        with Image.open(image_path) as image:
            image.load()
            result = predict_full_frame(image, args.title, encoder, prototypes, args.language)
        result["metadata"]["image_sha256"] = file_hash(image_path)
        write_json(out / "result.json", result)
        seal_files(out)
    print("Saved live zero-shot full-frame result:", Path(args.output) / "result.json")
