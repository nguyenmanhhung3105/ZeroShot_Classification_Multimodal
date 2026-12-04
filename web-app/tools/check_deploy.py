"""Readiness checks without network calls or credential values in output."""

import argparse
import ast
import hashlib
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", action="store_true")
    args = parser.parse_args()
    for path in [ROOT / "app.py", *ROOT.glob("backend/*.py"), *ROOT.glob("kaggle/*.py")]:
        ast.parse(path.read_text())
    manifest = json.loads((ROOT / "kaggle/runtime-manifest.json").read_text())
    runtime = ROOT / "kaggle/runtime.zip"
    assert hashlib.sha256(runtime.read_bytes()).hexdigest() == manifest["sha256"], "Runtime checksum mismatch"
    with zipfile.ZipFile(runtime) as bundle:
        assert all(
            Path(name).suffix in {".py", ".json"} and ".." not in Path(name).parts
            for name in bundle.namelist()
        )
    notebook = json.loads((ROOT / "kaggle/worker-template.ipynb").read_text())
    assert all(not cell.get("outputs") for cell in notebook["cells"])
    assert (ROOT / "public/classifier/index.html").is_file(), "Run python build.py first"
    assert not list((ROOT / "public").rglob("*.ipynb"))
    assert not list((ROOT / "public").rglob(".env*"))
    json.loads((ROOT / "vercel.json").read_text())
    if args.environment:
        required = [
            "PUBLIC_ORIGIN",
            "KAGGLE_KERNEL_ID",
            "UPSTASH_REDIS_REST_URL",
            "UPSTASH_REDIS_REST_TOKEN",
            "SESSION_SIGNING_KEY",
        ]
        missing = [key for key in required if not os.environ.get(key)]
        if not os.environ.get("KAGGLE_API_TOKEN") and not (
            os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
        ):
            missing.append("KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY)")
        if missing:
            raise SystemExit("Missing environment variable names only: " + ", ".join(missing))
        if len(os.environ["SESSION_SIGNING_KEY"]) < 32:
            raise SystemExit("SESSION_SIGNING_KEY is too short")
    print(
        "PASS: source syntax, runtime checksum, notebook template and public build. No external services were called."
    )


if __name__ == "__main__":
    main()
