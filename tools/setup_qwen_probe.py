"""Install an isolated local reference backend and download one pinned public model; no data upload."""

import os
import subprocess
import venv
from pathlib import Path

from fakeddit_v3.common import file_hash, read_json, safe_path, write_json


def setup():
    cfg = read_json("configs/fakeddit_v3/qwen_zero_probe_v1.json")
    assets = safe_path(cfg["assets"])
    task_env = safe_path(".venv-qwen-probe")
    owner = task_env / "project-qwen-probe.json"
    if task_env.exists() and not owner.exists():
        raise FileExistsError("Refusing to modify an environment not owned by this probe")
    task_env.mkdir(exist_ok=True)
    if not owner.exists():
        write_json(owner, dict(version=cfg["version"], purpose="isolated local VLM reference"))
    if not (task_env / "bin/python").exists():
        venv.EnvBuilder(with_pip=True).create(task_env)
    cache = assets.parent / "qwen_public_cache"
    cache.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PIP_CACHE_DIR": str(cache / "pip"),
        "HF_HOME": str(cache / "hf"),
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_XET": "1",
    }
    print("Install isolated mlx-vlm0.3.4 dependencies; existing .venv is unchanged", flush=True)
    subprocess.run(
        [
            str(task_env / "bin/python"),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--retries",
            "0",
            "--timeout",
            "15",
            "-r",
            "configs/fakeddit_v3/qwen_probe_requirements.txt",
        ],
        check=True,
        env=env,
    )
    frozen = subprocess.run(
        [str(task_env / "bin/python"), "-m", "pip", "freeze"], capture_output=True, text=True, check=True
    )
    (task_env / "requirements.lock.txt").write_text(frozen.stdout)
    if (assets / "origin.json").exists():
        origin = read_json(assets / "origin.json")
        if origin["repo"] != cfg["model_repo"] or origin["revision"] != cfg["model_revision"]:
            raise ValueError("Existing reference assets differ")
        for name, h in origin["hashes"].items():
            if file_hash(assets / name) != h:
                raise ValueError("Existing asset hash mismatch")
        print("Pinned reference assets already verified", flush=True)
        return
    os.environ.update(
        {
            k: env[k]
            for k in [
                "HF_HOME",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN",
                "HF_HUB_DISABLE_TELEMETRY",
                "HF_HUB_DISABLE_XET",
            ]
        }
    )
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=False)
    info = api.model_info(cfg["model_repo"], revision=cfg["model_revision"], files_metadata=True)
    if info.sha != cfg["model_revision"]:
        raise ValueError("Pinned remote revision mismatch")
    allowed = [
        s for s in info.siblings if Path(s.rfilename).suffix in {".json", ".safetensors", ".txt", ".jinja"}
    ]
    total = sum(s.size or 0 for s in allowed)
    if not 0 < total < 4_000_000_000:
        raise ValueError("Unexpected model download size")
    print(
        "Download one pinned public4-bit reference model,bytes=",
        total,
        "No images/titles uploaded.",
        flush=True,
    )
    snapshot_download(
        repo_id=cfg["model_repo"],
        revision=cfg["model_revision"],
        local_dir=str(assets),
        allow_patterns=[s.rfilename for s in allowed],
        token=False,
        max_workers=2,
    )
    hashes = {s.rfilename: file_hash(assets / s.rfilename) for s in allowed}
    for s in allowed:
        lfs = s.lfs
        expected = getattr(lfs, "sha256", None) if lfs else None
        if isinstance(lfs, dict):
            expected = lfs.get("sha256")
        if expected and hashes[s.rfilename] != expected:
            raise ValueError("Remote LFS digest mismatch: " + s.rfilename)
    model_config = read_json(assets / "config.json")
    if model_config["model_type"] != "qwen3_vl" or model_config["quantization"]["bits"] != 4:
        raise ValueError("Expected Qwen3VL4-bit model")
    write_json(
        assets / "origin.json",
        dict(
            repo=cfg["model_repo"],
            revision=cfg["model_revision"],
            upstream=cfg["upstream_model"],
            files=[s.rfilename for s in allowed],
            bytes=total,
            hashes=hashes,
            source="public pinned HuggingFace repository",
            input_data_uploaded=False,
            code_sha256=file_hash(Path(__file__)),
        ),
    )
    write_json(assets / "checksums.json", {**hashes, "origin.json": file_hash(assets / "origin.json")})
    frozen = subprocess.run(
        [str(task_env / "bin/python"), "-m", "pip", "freeze"], capture_output=True, text=True, check=True
    )
    (assets / "backend-requirements.lock.txt").write_text(frozen.stdout)
    print("Local VLM reference assets prepared; no inference or remote job was run.", flush=True)


if __name__ == "__main__":
    setup()
