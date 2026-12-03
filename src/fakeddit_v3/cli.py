"""Thin commands with explicit execution modes and no test executor."""

import argparse
import base64
import json

from .common import exclusive_output, read_json, safe_path, seal_files, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fakeddit v3: use prepare-only before execution; test is disabled"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("study")
    p.add_argument("--zero-config", required=True)
    p.add_argument("--few-config", required=True)
    p.add_argument("--dataset")
    p.add_argument("--runtime-lock")
    p.add_argument("--results-root", default="results")
    p.add_argument("--artifacts-root", default="artifacts/fakeddit_v3/studies")
    p.add_argument("--run-id")
    p.add_argument("--regime", choices=["zero_shot", "both"], default="zero_shot")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--output", help="New directory for prepare-only plan")
    p = commands.add_parser("score-study", help="Dev comparison using verified saved features; no encoder")
    p.add_argument("--dataset", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--prototypes", required=True)
    p.add_argument("--zero-config", required=True)
    p.add_argument("--output", required=True)
    for name in ["prepare", "build", "evaluate"]:
        p = commands.add_parser(name, aliases=["prepare-only"] if name == "prepare" else [])
        p.add_argument("--config", required=True)
        p.add_argument("--output", required=True)
        if name == "build":
            p.add_argument("--allow-source-access", action="store_true")
        if name == "evaluate":
            p.add_argument("--dataset", required=True)
            p.add_argument("--train-cache", required=True)
            p.add_argument("--dev-cache", required=True)
    p = commands.add_parser("encode")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", choices=["train", "dev"], required=True)
    p.add_argument("--runtime-lock", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--batch-size", type=int, default=1)
    # Full cohort acquisition is explicit and separate from the bounded trial downloader.
    p = commands.add_parser("runtime-lock")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer-dir", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("calibrate")
    p.add_argument("--dataset", required=True)
    p.add_argument("--dev-cache", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("seal")
    p.add_argument("--config", required=True)
    p.add_argument("--artifacts", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("predict")
    p.add_argument("--image", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--language", default="und")
    p.add_argument("--task", choices=["2way", "6way"], default="6way")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--bundle")
    group.add_argument("--zero-config")
    p.add_argument("--explain", action="store_true")
    p.add_argument("--spans", default="[]")
    p.add_argument("--output", required=True)
    p = commands.add_parser("replay")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("serve-gateway", help="Original web + authenticated Kaggle worker queue")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--web-host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
    p = commands.add_parser("serve")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
    p.add_argument("--public-origin", help="Exact browser HTTP origin for container binding")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--bundle")
    group.add_argument("--zero-config")
    group.add_argument("--demo-cases")
    p = commands.add_parser("smoke")
    p.add_argument("--output", required=True)
    p = commands.add_parser("download-images")
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=8)
    p = commands.add_parser("prepare-trial")
    p.add_argument("--downloads", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("run-trial")
    p.add_argument("--dataset", required=True)
    p.add_argument("--runtime-lock", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("download-cohort")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--stop-after", type=int)
    p = commands.add_parser("download-status")
    p.add_argument("--output", required=True)
    p = commands.add_parser("plan-balanced")
    p.add_argument("--pool", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--quota", type=int, default=500)
    p.add_argument("--max-candidates", type=int, default=800)
    p = commands.add_parser("acquire-balanced")
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=16)
    p = commands.add_parser("revise-balanced")
    p.add_argument("--plan", required=True)
    p.add_argument("--previous", required=True)
    p.add_argument("--context-audit", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "score-study":
        from pathlib import Path

        from .study import score_saved

        config = read_json(args.zero_config)
        bank = read_json(Path(args.zero_config).parent / config["bank"])
        score_saved(args.dataset, args.cache, args.prototypes, bank, config, args.output)
        result = dict(status="dev_comparison_completed_without_encoder")
    elif args.command == "study":
        from pathlib import Path

        from .study import execute_study, prepare_study

        zero_config, few_config = read_json(args.zero_config), read_json(args.few_config)
        bank = read_json(Path(args.zero_config).parent / zero_config["bank"])
        if args.prepare_only:
            if not args.output:
                parser.error("--output required for --prepare-only")
            prepare_study(zero_config, few_config, bank, args.output)
            result = dict(status="prepare_only")
        else:
            if not args.dataset or not args.runtime_lock:
                parser.error("--dataset and --runtime-lock required for execution")
            result = execute_study(
                args.dataset,
                args.runtime_lock,
                zero_config,
                few_config,
                bank,
                results_root=args.results_root,
                artifacts_root=args.artifacts_root,
                regime=args.regime,
                device=args.device,
                batch_size=args.batch_size,
                run_id=args.run_id,
            )
    elif args.command == "download-status":
        result = read_json(safe_path(args.output) / "progress.json")
        # Full ID lists remain in progress/manifest; status output stays readable for bounded cohorts.
        print(
            json.dumps({k: v for k, v in result.items() if k != "selected_ids"}, ensure_ascii=False, indent=2)
        )
        return
    elif args.command == "plan-balanced":
        from .balanced import plan_balanced

        plan = plan_balanced(args.pool, quota=args.quota, max_candidates=args.max_candidates)
        with exclusive_output(args.output) as stage:
            write_json(stage / "plan.json", plan)
            seal_files(stage)
        result = dict(status="planned", fingerprint=plan["fingerprint"])
    elif args.command == "acquire-balanced":
        from .balanced import acquire_balanced

        result = acquire_balanced(read_json(args.plan), args.output, workers=args.workers)
    elif args.command == "revise-balanced":
        from .balanced import revise_balanced

        plan = revise_balanced(read_json(args.plan), args.previous, args.context_audit)
        with exclusive_output(args.output) as stage:
            write_json(stage / "plan.json", plan)
            seal_files(stage)
        result = dict(status="revised_plan", fingerprint=plan["fingerprint"])
    elif args.command == "download-cohort":
        from .bulk_download import download_cohort

        result = download_cohort(read_json(args.config), args.output, stop_after=args.stop_after)
    elif args.command == "prepare-trial":
        from .trial import prepare_trial

        result = prepare_trial(read_json(args.downloads), args.output)
    elif args.command == "run-trial":
        from .trial import run_trial

        result = run_trial(args.dataset, args.runtime_lock, args.output)
    elif args.command == "download-images":
        from .acquisition import download_candidates

        result = download_candidates(read_json(args.plan), args.output, workers=args.workers)
    elif args.command in ["prepare", "prepare-only"]:
        from .protocol import prepare

        result = prepare(read_json(args.config), args.output)
    elif args.command == "build":
        from .dataset import build_dataset

        result = build_dataset(
            read_json(args.config), args.output, allow_source_access=args.allow_source_access
        )
    elif args.command == "runtime-lock":
        from .encoding import capture_runtime

        result = capture_runtime(args.checkpoint, args.tokenizer_dir, args.revision, args.output)
    elif args.command == "encode":
        from .dataset import read_split
        from .encoding import MetaCLIPEncoder, build_cache

        if args.batch_size < 1:
            raise ValueError("Positive encoding batch size required")
        rows, _, manifest = read_split(args.dataset, args.split)
        cache = build_cache(
            MetaCLIPEncoder(read_json(args.runtime_lock), device=args.device),
            rows,
            manifest["cohort"],
            args.output,
            batch_size=args.batch_size,
        )
        result = {"fingerprint": cache["fingerprint"], "samples": len(cache["ids"])}
    elif args.command == "evaluate":
        from .evaluation import run_grid
        from .workflow import feature_block

        train = feature_block(args.dataset, args.train_cache, "train")
        dev = feature_block(args.dataset, args.dev_cache, "dev", role="dev_model")
        result = run_grid(train, dev, read_json(args.config), args.output)
    elif args.command == "calibrate":
        from .calibration import calibrate
        from .models import load_head
        from .workflow import feature_block

        model = load_head(args.head)

        from .common import file_hash

        head_root = safe_path(args.head)
        head_spec = read_json(head_root / "model.json")
        identity = head_spec["metadata"].get("identity", {})
        blocks = []
        for role in ["cal_fit", "cal_eval", "dev_review"]:
            block = feature_block(args.dataset, args.dev_cache, "dev", role=role)
            if identity.get("cohort") != block["cohort"] or identity.get("backbone") != block["backbone"]:
                raise ValueError("Head/calibration cohort or backbone mismatch")
            block["logits"] = model.predict(block["v"], block["t"])["logits"]
            blocks.append(block)
        result = calibrate(
            *blocks,
            args.output,
            classifier_identity={
                "weights_sha256": file_hash(head_root / "weights.npz"),
                "model_sha256": file_hash(head_root / "model.json"),
                "cohort": identity["cohort"],
                "backbone": identity["backbone"],
            },
        )
    elif args.command == "seal":
        from .protocol import seal

        result = seal(read_json(args.config), args.artifacts, args.output)
    elif args.command == "predict":
        from .demo import InferenceService

        service = InferenceService(synthetic=args.synthetic, bundle=args.bundle, zero_config=args.zero_config)
        result = service.infer(
            dict(
                image=base64.b64encode(safe_path(args.image).read_bytes()).decode(),
                title=args.title,
                language=args.language,
                task=args.task,
                explain=args.explain,
                spans=json.loads(args.spans),
            )
        )
        with exclusive_output(args.output) as stage:
            write_json(stage / "result.json", result)
            seal_files(stage)
    elif args.command == "replay":
        from .demo import replay

        result = replay(read_json(args.input))
        with exclusive_output(args.output) as stage:
            write_json(stage / "result.json", result)
            seal_files(stage)
    elif args.command == "serve-gateway":
        from .demo_service import serve

        serve(args.port, web_host=args.web_host)
        return
    elif args.command == "serve":
        from .demo import InferenceService, make_server

        server = make_server(
            InferenceService(
                synthetic=args.synthetic,
                bundle=args.bundle,
                zero_config=args.zero_config,
                demo_cases=args.demo_cases,
            ),
            args.port,
            host=args.host,
            public_origin=args.public_origin,
        )
        print(f"Demo: http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return
    else:
        from .smoke import smoke

        result = smoke(args.output)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                in [
                    "status",
                    "fingerprint",
                    "samples",
                    "cohort",
                    "selected_method",
                    "execution_mode",
                    "test_opened",
                    "prediction_status",
                ]
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
