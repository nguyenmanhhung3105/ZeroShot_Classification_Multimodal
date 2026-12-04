"""Submit a private, bounded Kaggle notebook; never expose the account key to its code."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


class KaggleLauncher:
    def launch(self, run_id, bootstrap):
        origin = os.environ.get("PUBLIC_ORIGIN", "").rstrip("/")
        parsed = urlsplit(origin)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError("PUBLIC_ORIGIN must be an HTTPS origin")
        kernel = os.environ.get("KAGGLE_KERNEL_ID", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[a-z0-9-]+", kernel):
            raise ValueError("Invalid KAGGLE_KERNEL_ID")
        if not os.environ.get("KAGGLE_API_TOKEN") and not (
            os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
        ):
            raise ValueError("Missing backend Kaggle credentials")
        runtime = ROOT / "kaggle/runtime.zip"
        if not runtime.is_file():
            raise ValueError("Run tools/prepare_cloud_worker.py before deployment")
        notebook = json.loads((ROOT / "kaggle/worker-template.ipynb").read_text())
        bundle = os.environ.get("KAGGLE_FEWSHOT_BUNDLE_PATH") or None
        if bundle and (not bundle.startswith("/kaggle/input/") or ".." in bundle.split("/")):
            raise ValueError("Few-shot bundle must be a fixed /kaggle/input path")
        config = {"origin": origin, "run": run_id, "code": bootstrap, "fewshot_bundle": bundle}
        notebook["cells"][-1]["source"] = (
            "import json\n"
            "configuration = json.loads("
            + repr(json.dumps(config))
            + ")\n"
            + (ROOT / "kaggle/notebook_bootstrap.py").read_text()
        )
        title = kernel.split("/")[1].replace("-", " ")
        metadata = dict(
            id=kernel,
            title=title,
            code_file="worker.ipynb",
            language="python",
            kernel_type="notebook",
            is_private=True,
            enable_gpu=True,
            enable_internet=True,
            dataset_sources=json.loads(os.environ.get("KAGGLE_DATASET_SOURCES", "[]")),
            competition_sources=[],
            kernel_sources=[],
            model_sources=[],
        )
        with tempfile.TemporaryDirectory(prefix="fakeddit-launch-") as directory:
            path = Path(directory)
            (path / "worker.ipynb").write_text(json.dumps(notebook))
            (path / "kernel-metadata.json").write_text(json.dumps(metadata))
            # Keep user machine config out of the web adapter; credentials only come from env.
            env = dict(os.environ, KAGGLE_CONFIG_DIR=str(path / "config"))
            (path / "config").mkdir()
            subprocess.run(
                [sys.executable, "-m", "kaggle", "kernels", "push", "-p", directory, "--timeout", "14400"],
                env=env,
                capture_output=True,
                check=True,
                timeout=40,
            )

    @staticmethod
    def runtime_path():
        return ROOT / "kaggle/runtime.zip"
