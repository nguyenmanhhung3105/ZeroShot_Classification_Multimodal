"""Kaggle entry point: verified assets, zero-shot then optional few-shot; never test."""

import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def download(url, target, expected):
    if target.exists():
        if sha256(target) != expected:
            raise ValueError(f"Existing asset hash mismatch: {target.name}")
        return
    partial = target.with_suffix(target.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as dest:
        shutil.copyfileobj(source, dest, length=1024 * 1024)
    if sha256(partial) != expected:
        raise ValueError(f"Downloaded asset hash mismatch: {target.name}")
    partial.rename(target)


def main():
    inputs = Path("/kaggle/input")
    working = Path("/kaggle/working")
    working.mkdir(exist_ok=True)
    temporary = Path("/tmp/fakeddit-v3")
    temporary.mkdir(exist_ok=False)
    wheels = list(inputs.rglob("fakeddit_v3-3.0.0.dev1-py3-none-any.whl"))
    if len(wheels) != 1:
        raise ValueError("Missing or ambiguous code wheels")
    wheel = wheels[0]
    bundle = wheel.parent
    job = json.loads((bundle / "job.json").read_text())
    if job.get("wheel_sha256") and sha256(wheel) != job["wheel_sha256"]:
        raise ValueError("Code wheel hash mismatch")
    job["regime"] = globals().get("REGIME", job["regime"])
    print("RUN BUDGET:", json.dumps(job, ensure_ascii=False), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", f"{wheel}[encoder]"], check=True)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing an implicit CPU full run")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    from fakeddit_v3.common import read_json, verify_files
    from fakeddit_v3.encoding import capture_runtime
    from fakeddit_v3.study import execute_study

    candidates = []
    for p in inputs.rglob("manifest.json"):
        if read_json(p).get("cohort_fingerprint") == job["cohort_fingerprint"]:
            candidates.append(p.parent)
    if len(candidates) == 1:
        dataset = candidates[0]
    elif not candidates:
        archives = list(inputs.rglob(job.get("dataset_zip_name", "fakeddit_v32_train_dev.zip")))
        if len(archives) != 1 or sha256(archives[0]) != job["dataset_zip_sha256"]:
            raise ValueError("Missing/ambiguous dataset or ZIP hash mismatch")
        dataset = temporary / "dataset"
        dataset.mkdir(exist_ok=False)
        with zipfile.ZipFile(archives[0]) as archive:
            for item in archive.infolist():
                if not (dataset / item.filename).resolve().is_relative_to(dataset.resolve()):
                    raise ValueError("Unsafe ZIP path")
            archive.extractall(dataset)
    else:
        raise ValueError("Ambiguous dataset roots")
    verify_files(dataset)
    if read_json(dataset / "manifest.json").get("cohort_fingerprint") != job["cohort_fingerprint"]:
        raise ValueError("Extracted cohort fingerprint mismatch")
    if (dataset / "test").exists():
        raise ValueError("This development job must not mount test files")
    # Downloaded weights and input copies must not become returned result artifacts.
    assets = temporary / "assets"
    assets.mkdir(exist_ok=False)
    if shutil.disk_usage(working).free < 10 * 1024**3:
        raise RuntimeError("Insufficient working disk for verified model assets")
    spec = read_json(bundle / "assets.json")
    checkpoint = assets / "metaclip2_worldwide.pt"
    download(spec["checkpoint_origin"], checkpoint, spec["checkpoint_sha256"])
    tokenizer = assets / "xlm-v-base"
    tokenizer.mkdir()
    for name, expected in spec["tokenizer_files"].items():
        download(
            "https://huggingface.co/facebook/xlm-v-base/resolve/" + job["tokenizer_revision"] + "/" + name,
            tokenizer / name,
            expected,
        )
    lock = assets / "runtime-lock.json"
    capture_runtime(checkpoint, tokenizer, spec["revision"], lock)
    del spec
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    zero_config = read_json(bundle / "zeroshot.json")
    if job.get("method_version", zero_config["version"]) != zero_config["version"]:
        raise ValueError("Job/scorer revision mismatch")
    execute_study(
        dataset,
        str(lock),
        zero_config,
        read_json(bundle / "pilot.json"),
        read_json(bundle / "zeroshot_bank.json"),
        results_root=str(working / "results"),
        artifacts_root=str(working / "artifacts/fakeddit_v3/studies"),
        regime=job["regime"],
        device="cuda",
        batch_size=1,
        run_id=stamp + "_" + zero_config["version"].replace("-", "_"),
    )


if __name__ == "__main__":
    main()
