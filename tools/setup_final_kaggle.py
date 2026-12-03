"""Prepare final frozen job locally. No upload or submission."""

import shutil
import zipfile
from pathlib import Path

import numpy as np

from fakeddit_v3.common import exclusive_output, file_hash, read_json, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.zero_context import load_context_head
from fakeddit_v3.zeroshot import load_prototypes

out = Path("artifacts/fakeddit_v3/final9000_kaggle_v2")
root = Path("data/sources/fakeddit_v3/balanced_ctx77_quality_v36_final9000")
verify_files(root)
arrays = {}


def freeze(v):
    if isinstance(v, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = v
        return {"__array__": key}
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: freeze(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [freeze(x) for x in v]
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    return {"__class__": v.__class__.__module__ + "." + v.__class__.__name__, "attributes": freeze(vars(v))}


heads = {
    task: load_context_head("configs/fakeddit_v3/zero_context_candidate_v2.json", task)
    for task in ["2way", "6way"]
}
old = read_json(
    "results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1/plan.json"
)
study = Path("artifacts/fakeddit_v3/studies/20261130T153245Z_fakeddit_zs_v3")
p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
with exclusive_output(out) as stage:
    payload = stage / "payload"
    payload.mkdir()
    for name in ["final_engine.py", "calibrate_train_selected.py", "kaggle_kernel.py"]:
        shutil.copy2(Path("tools") / name, payload / name)
    shutil.copytree("src", payload / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2("pyproject.toml", payload / "pyproject.toml")
    write_json(payload / "frozen_zero.json", freeze(heads))
    np.savez_compressed(payload / "frozen_zero.npz", **arrays)
    np.savez_compressed(payload / "prior.npz", image=unit(p["image"].mean(1)), title=unit(p["title"].mean(1)))
    write_json(
        payload / "assets.json", read_json("artifacts/fakeddit_v3/full_comparison_v3/kaggle/code/assets.json")
    )
    cfg = dict(
        version="final9000_locked_v1",
        cohort=read_json(root / "manifest.json")["cohort_fingerprint"],
        batch_size=1,
        seeds=[11, 23, 37, 53, 71],
        support=old["support"],
        roles={k: old["roles"][k] for k in ["cal_fit", "cal_eval", "review"]},
        few_method="Semantic-Covariance frozen recipe: binary C1 balanced, six C10 unbalanced",
        zero_method="ContextualZero conservative v2; frozen historical train reference; transductive batches",
        selection="No tuning on new dev/test. Prior choices exposed historical dev.",
        train_role_policy="Disjoint held-out train IDs, all-seed support union excluded",
        test_enabled=True,
        query_samples=3000,
    )
    write_json(payload / "final_plan.json", cfg)
    with zipfile.ZipFile(stage / "final9000_payload.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in payload.rglob("*"):
            if path.is_file():
                z.write(path, str(path.relative_to(payload)))
        for path in root.rglob("*"):
            if path.is_file():
                z.write(path, "dataset/" + str(path.relative_to(root)))
    shutil.rmtree(payload)
    suffix = cfg["cohort"][:8] + "-" + file_hash(stage / "final9000_payload.zip")[:6]
    data_id = "nguyenhung3105/fakeddit-final9000-" + suffix
    write_json(
        stage / "dataset-metadata.json",
        dict(id=data_id, title=data_id.split("/")[1], licenses=[dict(name="other")]),
    )
    kernel = stage / "kernel"
    kernel.mkdir()
    shutil.copy2("tools/final_kernel.py", kernel / "kernel.py")
    write_json(
        kernel / "kernel-metadata.json",
        dict(
            id="nguyenhung3105/fakeddit-final-eval-" + suffix,
            title="fakeddit-final-eval-" + suffix,
            code_file="kernel.py",
            language="python",
            kernel_type="script",
            is_private=True,
            enable_gpu=True,
            enable_internet=True,
            dataset_sources=[data_id],
            competition_sources=[],
            kernel_sources=[],
        ),
    )
    write_json(
        stage / "preparation.json",
        dict(
            dataset_id=data_id,
            cohort=cfg["cohort"],
            payload_sha256=file_hash(stage / "final9000_payload.zip"),
        ),
    )
print("PREPARED", out)
