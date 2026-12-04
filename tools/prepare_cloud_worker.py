"""Build a source-only inference archive for web-app; no uploads, data reads or model execution."""

import ast
import hashlib
import json
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    source = ROOT / "src/fakeddit_v3"
    destination = ROOT / "web-app/kaggle"
    pending, modules = ["demo_worker"], {"__init__"}
    while pending:
        name = pending.pop()
        if name in modules:
            continue
        path = source / (name + ".py")
        if not path.is_file():
            raise ValueError(f"Unknown module: {name}")
        modules.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level:
                if node.level != 1 or not node.module or "." in node.module:
                    raise ValueError(f"Review dependency: {name}: {node.module}")
                pending.append(node.module)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    with zipfile.ZipFile(destination / "runtime.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(modules):
            archive.write(source / (name + ".py"), "src/fakeddit_v3/" + name + ".py")
        for folder in ["schemas", "templates"]:
            for path in sorted((source / folder).glob("*.json")):
                archive.write(path, f"src/fakeddit_v3/{folder}/{path.name}")
        archive.write(ROOT / "configs/fakeddit_v3/zeroshot_bank.json", "bank.json")
        archive.write(ROOT / "tools/kaggle_kernel.py", "asset_download.py")
        # Only public URLs and checksums; never copy checkpoints or credential files.
        manifest = ROOT / "configs/fakeddit_v3/model_assets.json"
        public = json.loads(manifest.read_text())
        archive.writestr(
            "assets.json",
            json.dumps(
                {
                    k: public[k]
                    for k in ["checkpoint_origin", "checkpoint_sha256", "tokenizer_files", "revision"]
                }
            ),
        )
        archive.write(destination / "run_worker.py", "run_worker.py")
        archive.writestr(
            "dependencies.json",
            json.dumps(project["dependencies"] + project["optional-dependencies"]["encoder"] + ["scipy>=1.10,<2"]),
        )
        archive.writestr("worker-settings.json", json.dumps({"fewshot_bundle": None}))
    digest = hashlib.sha256((destination / "runtime.zip").read_bytes()).hexdigest()
    (destination / "runtime-manifest.json").write_text(
        json.dumps({"sha256": digest, "modules": sorted(modules), "source_only": True}, indent=2) + "\n"
    )
    notebook = dict(
        nbformat=4,
        nbformat_minor=5,
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        cells=[
            dict(
                cell_type="markdown",
                metadata={},
                source=[
                    "# Private web inference worker\n",
                    "Submitted by the web backend. No dataset/training. Stops after the last browser session expires. The backend account key is never included.\n",
                ],
            ),
            dict(
                cell_type="code",
                metadata={},
                execution_count=None,
                outputs=[],
                source=["# Backend inserts a short-lived one-use bootstrap grant at launch.\n"],
            ),
        ],
    )
    (destination / "worker-template.ipynb").write_text(json.dumps(notebook, indent=2) + "\n")
    print(f"Prepared source-only runtime: {len(modules)} Python modules; no remote action")


if __name__ == "__main__":
    prepare()
