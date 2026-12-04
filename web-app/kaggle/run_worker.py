"""Install the existing inference runtime and run it under the notebook supervisor."""

# Runtime packages are installed below before importing the inference modules.
# ruff: noqa: E402

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
requirements = json.loads((root / "dependencies.json").read_text())
bundle = os.environ.get("DEMO_FEWSHOT_BUNDLE") or None
if bundle:
    # Keep preprocessing and model libraries consistent with the sealed training runtime.
    pinned = json.loads((Path(bundle) / "runtime-lock.json").read_text())["dependencies"]

    def normalize(name):
        return name.lower().replace("-", "_")

    names = {normalize(name) for name in pinned}
    requirements = [item for item in requirements if normalize(re.split(r"[<>=!~\[]", item)[0]) not in names]
    requirements.extend(f"{name}=={version.split('+', 1)[0]}" for name, version in pinned.items())
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *requirements], check=True)
sys.path.insert(0, str(root / "src"))

import torch
from asset_download import download

from fakeddit_v3 import demo_worker
from fakeddit_v3.common import read_json
from fakeddit_v3.encoding import capture_runtime


class CloudClient(demo_worker.Client):
    def post(self, path, body):
        if path == "/worker/update" and body.get("update", {}).get("rows"):
            body = copy.deepcopy(body)
            sent = getattr(self, "display_sent", set())
            for row in body["update"]["rows"]:
                metadata = row.get("record", {}).get("metadata", {})
                image = metadata.get("display_image")
                if not isinstance(image, str):
                    continue
                digest = hashlib.sha256(image.encode()).hexdigest()
                parts = [image[i : i + 768 * 1024] for i in range(0, len(image), 768 * 1024)]
                if (body["id"], digest) not in sent:
                    for index, data in enumerate(parts):
                        super().post(
                            "/worker/display",
                            {
                                "id": body["id"],
                                "lease": body["lease"],
                                "digest": digest,
                                "part": index,
                                "data": data,
                            },
                        )
                    sent.add((body["id"], digest))
                metadata.pop("display_image")
                metadata["display_image_ref"] = {"sha256": digest, "parts": len(parts)}
            # Keep only the current job's small digest cache, never retain image bytes here.
            self.display_sent = {entry for entry in sent if entry[0] == body["id"]}
        value = super().post(path, body)
        if path == "/worker/claim" and value.get("job"):
            job = value["job"]
            upload = job["payload"].pop("image_upload", None)
            if upload:
                job["payload"]["image"] = "".join(
                    super(CloudClient, self).post(
                        "/worker/image", {"id": job["id"], "lease": job["lease"], "part": i}
                    )["data"]
                    for i in range(upload["parts"])
                )
        return value


demo_worker.Client = CloudClient
if not torch.cuda.is_available():
    raise RuntimeError("GPU unavailable; enable GPU and check Kaggle quota")
spec = read_json(root / "assets.json")
assets = root / "model_assets"
assets.mkdir(exist_ok=True)
checkpoint = assets / "metaclip2_worldwide.pt"
download(spec["checkpoint_origin"], checkpoint, spec["checkpoint_sha256"])
tokenizer = assets / "tokenizer"
tokenizer.mkdir(exist_ok=True)
for name, expected in spec["tokenizer_files"].items():
    download(
        "https://huggingface.co/facebook/xlm-v-base/resolve/"
        + spec["revision"].split("tokenizer:")[-1]
        + "/"
        + name,
        tokenizer / name,
        expected,
    )
runtime_lock = assets / "runtime-lock.json"
capture_runtime(checkpoint, tokenizer, spec["revision"], runtime_lock)
# Optional bundle path is fixed by deployment config, never supplied by an end user.
demo_worker.run(str(runtime_lock), str(root / "bank.json"), bundle=bundle, max_seconds=14400)
