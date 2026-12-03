# ruff: noqa: E402
"""Kaggle final executor. Temporary inputs/assets excluded from returned output."""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

archives = list(Path("/kaggle/input").rglob("final9000_payload.zip"))
root = Path("/tmp/fakeddit-final9000")
root.mkdir(exist_ok=False)
if len(archives) == 1:
    with zipfile.ZipFile(archives[0]) as z:
        for n in z.namelist():
            assert (root / n).resolve().is_relative_to(root.resolve())
        z.extractall(root)
elif not archives:
    import shutil

    plans = list(Path("/kaggle/input").rglob("final_plan.json"))
    assert len(plans) == 1, "Missing or ambiguous final payload"
    shutil.copytree(plans[0].parent, root, dirs_exist_ok=True)
else:
    raise ValueError("Ambiguous payload archives")
os.chdir(root)
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "src"))
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-e", ".[encoder,research]", "Pillow==13.0.0"], check=True
)
import torch

assert torch.cuda.is_available(), "CUDA required"
from kaggle_kernel import download

from fakeddit_v3.common import verify_files
from fakeddit_v3.encoding import capture_runtime

verify_files(root / "dataset")
spec = json.loads((root / "assets.json").read_text())
assets = root / "assets"
assets.mkdir()
checkpoint = assets / "metaclip.pt"
download(spec["checkpoint_origin"], checkpoint, spec["checkpoint_sha256"])
tok = assets / "tokenizer"
tok.mkdir()
revision = "68c75dd7733d2640b3a98114e3e94196dc543fe1"
for name, h in spec["tokenizer_files"].items():
    download("https://huggingface.co/facebook/xlm-v-base/resolve/" + revision + "/" + name, tok / name, h)
lock = assets / "runtime.json"
capture_runtime(checkpoint, tok, spec["revision"], lock)
subprocess.run(
    [sys.executable, "final_engine.py", str(lock), "/kaggle/working/results/final9000"], check=True
)
