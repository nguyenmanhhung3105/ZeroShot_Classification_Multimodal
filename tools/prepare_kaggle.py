"""Build local Kaggle code/input metadata; never upload or dispatch a job."""

import argparse
import shutil
import zipfile
from pathlib import Path

from fakeddit_v3.common import digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.study import prepare_study


def prepare(
    wheel, output, *, owner="nguyenhung3105", revision="v3", cohort_path=None, dataset_zip=None, data_id=None
):
    repo = Path(__file__).resolve().parents[1]
    configs = repo / "configs/fakeddit_v3"
    if revision not in {"v1", "v2", "v3"}:
        raise ValueError("Unknown study revision")
    if revision == "v3" and not cohort_path:
        raise ValueError("v3 requires explicit cohort, dataset ZIP and data ID")
    zero_name = {"v1": "zeroshot.json", "v2": "zeroshot_v2.json", "v3": "zeroshot_v3_all.json"}[revision]
    bank_name = "zeroshot_bank.json" if revision == "v1" else "zeroshot_bank_v2.json"
    zero, few, bank = [read_json(configs / n) for n in [zero_name, "pilot.json", bank_name]]
    zero["bank"] = "zeroshot_bank.json"  # Canonical filename inside the uploaded bundle.
    runtime = read_json(repo / "artifacts/fakeddit_v3/assets/runtime-lock.json")
    cohort_root = (
        Path(cohort_path) if cohort_path else repo / "data/sources/fakeddit_v3/balanced500_ctx77_v32"
    )
    cohort = read_json(cohort_root / "manifest.json")
    zip_name = "fakeddit_v32_train_dev.zip"
    zip_hash = "58e4f680c698437db839dc62a2820c6924f8251b4f1dda16bec72cb35686f04a"
    query_count = 1500
    if cohort_path:
        from fakeddit_v3.common import verify_files

        if revision not in {"v2", "v3"} or not dataset_zip or not data_id:
            raise ValueError("Custom cohort requires v2/v3, dataset ZIP and explicit data ID")
        verify_files(cohort_root)
        if (cohort_root / "test").exists():
            raise ValueError("Development bundle must not include test")
        spec = cohort["validate_roles"]
        roles_path = (cohort_root / spec["file"]).resolve()
        if not roles_path.is_relative_to(cohort_root.resolve()) or file_hash(roles_path) != spec["sha256"]:
            raise ValueError("Frozen validate roles checksum mismatch")
        roles = read_json(roles_path)
        query_count = sum(role == "dev_model" for role in roles.values())
        zero = read_json(configs / ("zeroshot_v3_all.json" if revision == "v3" else "zeroshot_quality_v33.json"))
        if (
            zero["cohort_fingerprint"] != cohort["cohort_fingerprint"]
            or zero["expected_query_count"] != query_count
        ):
            raise ValueError("Quality config/cohort mismatch")
        zero["bank"] = "zeroshot_bank.json"
        zip_name, zip_hash = Path(dataset_zip).name, file_hash(dataset_zip)
        with zipfile.ZipFile(dataset_zip) as archive:
            names = archive.namelist()
            if any(
                Path(name).is_absolute() or ".." in Path(name).parts or "test" in Path(name).parts
                for name in names
            ):
                raise ValueError("Unsafe/test file in development archive")
            import json

            if json.loads(archive.read("manifest.json")) != cohort:
                raise ValueError("Archive/cohort manifest mismatch")
    bundle_fingerprint = digest(
        dict(
            wheel=file_hash(wheel),
            zero=zero,
            few=few,
            bank=bank,
            kernel=file_hash(repo / "tools/kaggle_kernel.py"),
            cohort=cohort["cohort_fingerprint"],
            dataset_zip_sha256=zip_hash,
        )
    )
    code_id = owner + "/fakeddit-v3-code-" + bundle_fingerprint[:12]
    data_id = data_id or owner + "/fakeddit-v32-train-dev-min5-balanced500"
    with exclusive_output(output) as stage:
        code = stage / "code"
        code.mkdir()
        shutil.copy2(wheel, code / Path(wheel).name)
        for name, value in [("zeroshot.json", zero), ("pilot.json", few), ("zeroshot_bank.json", bank)]:
            write_json(code / name, value)
        write_json(
            code / "assets.json",
            {
                k: runtime[k]
                for k in ["checkpoint_origin", "checkpoint_sha256", "tokenizer_files", "revision"]
            },
        )
        write_json(
            code / "job.json",
            dict(
                regime="zero_shot",
                cohort_fingerprint=cohort["cohort_fingerprint"],
                dataset_zip_sha256=zip_hash,
                dataset_zip_name=zip_name,
                tokenizer_revision="68c75dd7733d2640b3a98114e3e94196dc543fe1",
                query_samples=query_count,
                support_per_class_if_fewshot=64,
                test_enabled=False,
                method_version=zero["version"],
                wheel_sha256=file_hash(wheel),
            ),
        )
        write_json(
            code / "dataset-metadata.json",
            dict(id=code_id, title=code_id.split("/")[1], licenses=[dict(name="other")]),
        )
        for regime in ["zero_shot", "both"]:
            kernel = stage / ("kernel_" + regime)
            kernel.mkdir()
            script = f"REGIME = {regime!r}\n" + (repo / "tools/kaggle_kernel.py").read_text()
            (kernel / "kernel.py").write_text(script)
            write_json(
                kernel / "kernel-metadata.json",
                dict(
                    id=owner + "/fakeddit-v3-" + regime.replace("_", "-") + "-" + bundle_fingerprint[:8],
                    title="fakeddit-v3-" + regime.replace("_", "-") + "-" + bundle_fingerprint[:8],
                    code_file="kernel.py",
                    language="python",
                    kernel_type="script",
                    is_private=True,
                    enable_gpu=True,
                    machine_shape="NvidiaTeslaT4",
                    enable_internet=True,
                    dataset_sources=[data_id, code_id],
                    competition_sources=[],
                    kernel_sources=[],
                ),
            )
        prepare_study(zero, few, bank, stage / "plan")
        write_json(
            stage / "preparation.json",
            dict(
                code_dataset=code_id,
                data_dataset=data_id,
                uploaded=False,
                job_started=False,
                wheel_sha256=file_hash(wheel),
                bundle_fingerprint=bundle_fingerprint,
                methods=zero["methods"],
                test_enabled=False,
            ),
        )
        seal_files(stage)
    return code_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--revision", choices=["v1", "v2", "v3"], default="v3")
    parser.add_argument("--cohort")
    parser.add_argument("--dataset-zip")
    parser.add_argument("--data-id")
    args = parser.parse_args()
    print(
        prepare(
            args.wheel,
            args.output,
            revision=args.revision,
            cohort_path=args.cohort,
            dataset_zip=args.dataset_zip,
            data_id=args.data_id,
        )
    )
