"""Dev-only study orchestration and exports into the agreed results hierarchy."""

import csv
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .common import digest, file_hash, read_json, safe_path, seal_files, write_json
from .dataset import read_split
from .encoding import MetaCLIPEncoder, build_cache
from .evaluation import run_grid
from .workflow import feature_block
from .zeroshot import build_prototypes, load_prototypes, run_comparison, validate_bank


def query_budget(config):
    count = config.get("expected_query_count", 1500)
    if type(count) is not int or count < 1:
        raise ValueError("Positive explicit query budget required")
    if config.get("query_role", "dev_model") != "dev_model" or config.get("test_enabled") is not False:
        raise ValueError("Only dev_model with test disabled is supported")
    if count != 1500 and not config.get("cohort_fingerprint"):
        raise ValueError("Changed query budget requires an explicit cohort fingerprint")
    return count


def prepare_study(zero_config, few_config, bank, output):
    """No runtime/data access and no remote dispatch."""
    from .common import exclusive_output

    validate_bank(bank)
    if zero_config.get("test_enabled") is not False or few_config.get("test_enabled") is not False:
        raise ValueError("Test must remain disabled")
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                status="prepare_only",
                zero_config=zero_config,
                few_config=few_config,
                bank_fingerprint=digest(bank),
                query_role="dev_model",
                expected_query_count=query_budget(zero_config),
                support_per_class=few_config["quota"],
                support_per_seed=6 * few_config["quota"],
                seeds=few_config["seeds"],
                weights_loaded=False,
                data_accessed=False,
                test_opened=False,
                prompt_review=bank["review_status"],
            ),
        )
        seal_files(stage)


def _publish(source, target, extra, row):
    from .common import exclusive_output

    with exclusive_output(target) as stage:
        if source:
            shutil.copytree(source, stage, dirs_exist_ok=True)
        for name, path in extra.items():
            shutil.copy2(path, stage / name)
        write_json(stage / "summary.json", row)
        with (stage / "summary.tsv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["method", "n", "macro_f1_mean", "macro_f1_std", "scientific_claim"])
            writer.writerow([row["method"], row["n"], row["mean"], row["std"], "development_only"])
        seal_files(stage)


def execute_study(
    dataset,
    runtime_lock,
    zero_config,
    few_config,
    bank,
    *,
    results_root="results",
    artifacts_root="artifacts/fakeddit_v3/studies",
    regime="zero_shot",
    device="cpu",
    batch_size=1,
    run_id=None,
):
    if regime not in ["zero_shot", "both"] or batch_size < 1:
        raise ValueError("Invalid study execution settings")
    validate_bank(bank)
    expected_count = query_budget(zero_config)
    if few_config.get("test_enabled") is not False:
        raise ValueError("Test must remain disabled")
    # Check sealed cohort/roles before loading expensive model assets.
    expected_cohort = zero_config.get("cohort_fingerprint")
    if expected_cohort:
        manifest = read_json(safe_path(dataset) / "manifest.json")
        if manifest.get("cohort_fingerprint") != expected_cohort:
            raise ValueError("Configured cohort fingerprint mismatch")
        spec = manifest.get("validate_roles", {})
        roles_path = safe_path(safe_path(dataset) / spec.get("file", "validate_roles.json"))
        if not roles_path.is_relative_to(safe_path(dataset)) or file_hash(roles_path) != spec.get("sha256"):
            raise ValueError("Frozen validate roles checksum mismatch")
        roles = read_json(roles_path)
        if sum(role == "dev_model" for role in roles.values()) != expected_count:
            raise ValueError("Configured query count mismatch")
    run_id = (
        run_id
        or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + digest([zero_config, few_config, bank])[:10]
    )
    if not run_id or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id
    ):
        raise ValueError("Unsafe run ID")
    root = safe_path(Path(artifacts_root) / run_id)
    root.mkdir(parents=True, exist_ok=False)
    result_root = safe_path(results_root)
    write_json(
        root / "config.json",
        dict(
            zero_shot=zero_config,
            few_shot=few_config,
            regime=regime,
            device=device,
            batch_size=batch_size,
            runtime_lock=runtime_lock,
        ),
    )
    write_json(root / "bank.json", bank)
    write_json(root / "status.json", dict(status="running", run_id=run_id, test_opened=False))

    def log(message):
        text = datetime.now(UTC).isoformat() + " " + message
        print(text, flush=True)
        with (root / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")

    log("Start dev-only study; test is disabled")
    try:
        encoder = MetaCLIPEncoder(read_json(runtime_lock), device=device)
        # All classifiers reuse one dev cache. Encoding does not use sample labels.
        splits = ["dev"] if regime == "zero_shot" else ["train", "dev"]
        for split in splits:
            log(f"Encode {split}, batch={batch_size}, device={device}")
            rows, _, manifest = read_split(dataset, split)
            build_cache(encoder, rows, manifest["cohort"], root / f"{split}_cache", batch_size=batch_size)
        proto = build_prototypes(
            encoder, bank, root / "prototypes", control_seeds=zero_config["control_seeds"]
        )
        log("Prototype bank encoded; start zero-shot comparison")
        del encoder
        dev = feature_block(dataset, root / "dev_cache", "dev", role="dev_model")
        if len(dev["ids"]) != expected_count or dev["synthetic"]:
            raise ValueError("Development study requires the configured real query role")
        zero = run_comparison(dev, proto, zero_config, root / "zero_evaluation")
        published = []
        extras = {
            name: root / "zero_evaluation" / name
            for name in ["config.json", "identity.json", "ids.json", "labels.json"]
        }
        extras["bank.json"] = root / "bank.json"
        for method, value in zero.items():
            target = result_root / "zero_shot" / method / f"dev_n{expected_count}" / run_id
            _publish(
                root / "zero_evaluation" / method,
                target,
                extras,
                dict(
                    method=method,
                    n=expected_count,
                    mean=value["macro_f1_mean"],
                    std=value["macro_f1_std"],
                    results=value,
                    shared_artifacts=str(root),
                    regime="zero_shot",
                ),
            )
            published.append(str(target))
        if regime == "both":
            log("Start support-only few-shot grid")
            train = feature_block(dataset, root / "train_cache", "train")
            few = run_grid(train, dev, few_config, root / "few_evaluation")
            for method, value in few["methods"].items():
                target = (
                    result_root
                    / "few_shot"
                    / method
                    / f"dev_n{expected_count}_shot{few_config['quota']}"
                    / run_id
                )
                from .common import exclusive_output

                with exclusive_output(target) as stage:
                    for name in ["config.json", "identity.json", "support.json", "dev_labels.json"]:
                        shutil.copy2(root / "few_evaluation" / name, stage / name)
                    for run in value["runs"]:
                        shutil.copytree(
                            root / "few_evaluation" / run["artifact"], stage / f"seed_{run['seed']}"
                        )
                    write_json(stage / "summary.json", value)
                    with (stage / "summary.tsv").open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.writer(stream, delimiter="\t")
                        writer.writerow(["method", "n", "shot_per_class", "macro_f1_mean", "macro_f1_std"])
                        writer.writerow(
                            [method, expected_count, few_config["quota"], value["mean"], value["std"]]
                        )
                    seal_files(stage)
                published.append(str(target))
        write_json(
            root / "status.json",
            dict(
                status="passed",
                run_id=run_id,
                published=published,
                test_opened=False,
                automatic_method_selection=False,
            ),
        )
        write_json(root / "source.json", {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")})
        log("Completed; no test predictions")
        seal_files(root)
        return read_json(root / "status.json")
    except BaseException as error:
        log(type(error).__name__ + ": " + str(error))
        write_json(
            root / "status.json",
            dict(
                status="failed",
                run_id=run_id,
                error=type(error).__name__ + ": " + str(error),
                test_opened=False,
            ),
        )
        raise


def score_saved(dataset, cache, prototypes, bank, config, output):
    """Compare on existing verified features without loading a backbone again."""
    block = feature_block(dataset, cache, "dev", role="dev_model")
    return run_comparison(block, load_prototypes(prototypes, bank), config, output)
