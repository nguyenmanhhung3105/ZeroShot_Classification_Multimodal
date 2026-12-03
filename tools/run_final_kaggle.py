"""Quota -> private payload upload -> one submission -> resume-safe monitoring/output."""

import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from run_kaggle import submitted_reference

root = Path(__file__).resolve().parents[1]
bundle = root / "artifacts/fakeddit_v3/final9000_kaggle_v2"
cli = root / ".venv/bin/kaggle"
receipt = bundle / "launch.json"


def call(args, timeout=180, retry=False):
    for attempt in range(5 if retry else 1):
        try:
            r = subprocess.run([str(cli), *args], text=True, capture_output=True, timeout=timeout)
            if r.returncode:
                raise RuntimeError(r.stderr or r.stdout)
            return r.stdout
        except (RuntimeError, subprocess.TimeoutExpired):
            if not retry or attempt == 4:
                raise
            time.sleep(2**attempt)


def save(state):
    receipt.write_text(json.dumps(state, indent=2) + "\n")


def dataset_ready(dataset_id):
    """Status permission errors are not evidence a private dataset is absent."""
    try:
        status = json.loads(call(["datasets", "status", dataset_id, "--format", "json"], retry=True))
        return str(status.get("status", "")).lower() == "ready"
    except RuntimeError as error:
        if "403" not in str(error) and "Forbidden" not in str(error):
            raise
        files = json.loads(call(["datasets", "files", dataset_id, "--format", "json"], retry=True))

        def has_payload(value):
            if isinstance(value, str):
                return value.rsplit("/", 1)[-1] == "final9000_payload.zip"
            if isinstance(value, dict):
                return any(has_payload(v) for v in value.values())
            if isinstance(value, list):
                return any(has_payload(v) for v in value)
            return False

        if not has_payload(files):
            raise RuntimeError(
                "Dataset status denied and final payload not confirmed; no upload or job sent"
            ) from error
        print(
            "[INPUT VERIFIED] Private dataset files accessible; payload confirmed despite status403",
            flush=True,
        )
        return True


def main(new_run=False):
    print("[KAGGLE QUOTA]", call(["quota"], retry=True), flush=True)
    if new_run and receipt.exists():
        previous = json.loads(receipt.read_text())
        if not previous.get("kernel_reference"):
            raise RuntimeError("Previous submission unconfirmed; cannot start another job")
        status = call(["kernels", "status", previous["kernel_reference"]], retry=True)
        if not re.search(r"\b(cancelled|canceled|cancel_acknowledged|complete|error|failed)\b", status, re.I):
            raise RuntimeError("Previous job has not stopped; no new job submitted: " + status)
        archive = receipt.with_name(
            "launch_previous_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + ".json"
        )
        receipt.rename(archive)
        print("[PREVIOUS RECEIPT]", archive, flush=True)
    if not (bundle / "preparation.json").exists():
        subprocess.run([sys.executable, str(root / "tools/setup_final_kaggle.py")], cwd=root, check=True)
    prep = json.loads((bundle / "preparation.json").read_text())
    meta = json.loads((bundle / "kernel/kernel-metadata.json").read_text())
    if receipt.exists():
        state = json.loads(receipt.read_text())
        assert state["payload_sha256"] == prep["payload_sha256"], "Resume payload changed"
        if state.get("status") == "collected":
            print("[ALREADY COMPLETE]", state["download"])
            return
        if not state.get("kernel_reference"):
            raise RuntimeError(
                "Previous submission not confirmed; inspect receipt and Kaggle before retrying"
            )
    else:
        print(
            "[BUDGET] 3000 train /3000 dev /3000 test;64/source class;5 seeds;10 heads; frozen zero; GPU; no grid search",
            flush=True,
        )
        print("[UPLOAD]", prep["dataset_id"], flush=True)
        status = subprocess.run(
            [str(cli), "datasets", "status", prep["dataset_id"]], capture_output=True, text=True, timeout=180
        )
        if status.returncode and "404" in (status.stderr + status.stdout):
            print(call(["datasets", "create", "-p", str(bundle), "-r", "skip"], timeout=1800), flush=True)
        for _ in range(90):
            if dataset_ready(prep["dataset_id"]):
                break
            time.sleep(10)
        else:
            raise TimeoutError("Dataset processing not ready; no job submitted")
        state = dict(
            status="submitting",
            requested_kernel=meta["id"],
            created=datetime.now(UTC).isoformat(),
            payload_sha256=prep["payload_sha256"],
        )
        save(state)
        try:
            output = call(["kernels", "push", "-p", str(bundle / "kernel")], timeout=180)
        except BaseException as error:
            state["last_error"] = str(error)
            state["status"] = "submission_conflict" if "409" in str(error) else "submission_unconfirmed"
            save(state)
            raise
        state["push_output"] = output
        save(state)
        state.update(submitted_reference(output, "nguyenhung3105"), status="submitted")
        save(state)
        print(output, flush=True)
    try:
        print("[MONITOR]", state["kernel_reference"], "receipt", receipt, flush=True)
        for _ in range(1440):
            status = call(["kernels", "status", state["kernel"]], retry=True)
            print("[STATUS]", status.strip(), flush=True)
            if "complete" in status.lower():
                break
            if "error" in status.lower() or "cancel" in status.lower():
                raise RuntimeError(status)
            time.sleep(20)
        else:
            raise TimeoutError("Monitoring timed out; rerun same command to resume")
        target = (
            root
            / "results/final_evaluation/metaclip2_worldwide/train3000_dev3000_test3000"
            / state["created"].replace(":", "").replace("+", "_")
        )
        target.mkdir(parents=True, exist_ok=True)
        print("[DOWNLOAD]", target, flush=True)
        print(
            call(
                ["kernels", "output", state["kernel_reference"], "-p", str(target)], timeout=7200, retry=True
            ),
            flush=True,
        )
        from fakeddit_v3.common import verify_files

        seals = list(target.rglob("final9000/checksums.json"))
        if len(seals) != 1:
            raise RuntimeError("Downloaded final result seal missing or ambiguous")
        verify_files(seals[0].parent)
        state.update(status="collected", download=str(target))
        save(state)
        print("[DONE]", seals[0].parent, flush=True)
    except BaseException:
        print("[RESUME] .venv/bin/python tools/run_final_kaggle.py ; do not resubmit manually", flush=True)
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--new-run", action="store_true", help="Start a new version after the previous job has stopped"
    )
    main(new_run=parser.parse_args().new_run)
