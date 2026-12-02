"""One command: quota, guarded submission, pinned monitoring, download and verified collection."""

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from collect_kaggle import collect

from fakeddit_v3.common import read_json, safe_path, write_json

DEFAULT_KERNEL = "artifacts/fakeddit_v3/full_comparison_v3/kaggle/kernel_both"


def submitted_reference(output, owner):
    version = re.search(r"Kernel version (\d+) successfully pushed", output, re.I)
    kernels = set(
        re.findall(
            r"https://(?:www\.)?kaggle\.com/(?:code/)?([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)(?=[\s.,)]|$)", output
        )
    )
    if not version or len(kernels) != 1:
        raise RuntimeError(
            "Push returned no unambiguous kernel URL/version; inspect Kaggle, do not resubmit blindly"
        )
    kernel = kernels.pop()
    if kernel.split("/")[0].casefold() != owner.casefold():
        raise RuntimeError("Submitted kernel URL belongs to an unexpected owner")
    return dict(
        kernel=kernel,
        kernel_reference=kernel + "/" + version.group(1),
        kernel_url="https://www.kaggle.com/code/" + kernel,
    )


def parse_kernel_list(raw):
    """CLI 2.2.5 returns 'Not found' with exit code zero for an empty search."""
    text = raw.strip()
    if text in {"Not found", "No kernels found", "No kernels found."}:
        return []
    try:
        rows = json.loads(text)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Unexpected kernel-list response; refusing to submit without a duplicate check"
        ) from error
    if (
        not isinstance(rows, list)
        or len(rows) >= 200
        or any(
            not isinstance(r, dict) or not isinstance(r.get("ref"), str) or len(r["ref"].split("/")) != 2
            for r in rows
        )
    ):
        raise RuntimeError("Cannot confirm existing kernels safely")
    return rows


def launch(
    kernel_folder=DEFAULT_KERNEL, *, resume=None, poll=20, timeout=14400, new_run=False, download_timeout=7200
):
    if not 1 <= poll <= 60 or timeout < 1:
        raise ValueError("Invalid monitoring interval/timeout")
    if download_timeout < 1:
        raise ValueError("Invalid download timeout")
    cli = Path(sys.executable).with_name("kaggle")
    if not cli.is_file():
        raise RuntimeError("Kaggle CLI missing in this Python environment")
    if resume:
        receipt = safe_path(resume)
        state = read_json(receipt)
        if not state.get("kernel_reference"):
            raise RuntimeError("Submission has no confirmed version; inspect Kaggle before submitting again")
    else:
        kernel_folder = safe_path(kernel_folder)
        metadata = read_json(kernel_folder / "kernel-metadata.json")
        # A repeated normal command follows an existing submission instead of pushing again.
        previous = sorted(Path("artifacts/fakeddit_v3/kaggle_launches").glob("*/launch.json"), reverse=True)
        for candidate in [] if new_run else previous:
            saved = read_json(candidate)
            if saved.get("kernel") != metadata["id"] or saved.get("status") == "preparing":
                continue
            if not saved.get("kernel_reference") and saved.get("push_output"):
                recovered = submitted_reference(saved["push_output"], metadata["id"].split("/")[0])
                saved.update(status="submitted", **recovered)
                write_json(candidate, saved)
            if not saved.get("kernel_reference"):
                raise RuntimeError(
                    "An earlier push is uncertain; inspect its receipt before any new submission"
                )
            print("[RESUME EXISTING] " + saved["kernel_reference"], flush=True)
            return launch(resume=candidate, poll=poll, timeout=timeout, download_timeout=download_timeout)
        folder = Path("artifacts/fakeddit_v3/kaggle_launches") / datetime.now(UTC).strftime(
            "%Y%m%dT%H%M%S_%fZ"
        )
        folder.mkdir(parents=True, exist_ok=False)
        receipt = folder.resolve() / "launch.json"
        state = dict(status="preparing", kernel=metadata["id"], poll=poll, timeout=timeout)
        write_json(receipt, state)

    def log(message):
        line = datetime.now(UTC).isoformat() + " " + message
        print(line, flush=True)
        with (receipt.parent / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def command(args, *, retry_read=False):
        for attempt in range(3 if retry_read else 1):
            is_download = args[:2] == ["kernels", "output"]
            result = subprocess.run(
                [str(cli), *args],
                text=True,
                capture_output=True,
                timeout=download_timeout if is_download else 600,
            )
            if result.returncode == 0:
                return result.stdout.strip()
            message = (result.stderr + result.stdout).strip()
            submitted_read_pending = (
                bool(state.get("kernel_reference"))
                and args[:2] in [["kernels", "status"], ["kernels", "output"]]
                and re.search(r"403|404|permission.*denied|cannot access kernel|not found", message, re.I)
                and not re.search(r"401|unauthenticated|unauthorized|invalid.*token", message, re.I)
            )
            if (
                not retry_read
                or not (
                    submitted_read_pending
                    or re.search(
                        r"429|50[0234]|timed?\s*out|NameResolution|ConnectionError|Max retries", message, re.I
                    )
                )
                or attempt == 2
            ):
                raise RuntimeError(message or "Kaggle CLI failed")
            log("Read temporarily failed; retrying the same reference")
            time.sleep(2**attempt)
        raise RuntimeError("Read retry exhausted")

    try:
        log("[KAGGLE QUOTA]\n" + command(["quota"], retry_read=True))
        if resume and state.get("status") == "collected":
            log("[DONE] This run was already collected; no resubmission or overwrite")
            return state
        if not resume:
            job_path = safe_path(kernel_folder).parent / "code/job.json"
            budget = (
                read_json(job_path) if job_path.is_file() else {"query_samples": 1500, "test_enabled": False}
            )
            if (
                budget.get("test_enabled") is not False
                or type(budget.get("query_samples")) is not int
                or budget["query_samples"] < 1
            ):
                raise ValueError("Invalid prepared development budget")
            log(
                "[RUN BUDGET] "
                + metadata["id"]
                + f"; dev n={budget['query_samples']}; batch=1; test disabled; timeout="
                + str(timeout)
            )
            owner, slug = metadata["id"].split("/")
            raw = command(
                ["kernels", "list", "--mine", "--search", slug, "--page-size", "200", "--format", "json"],
                retry_read=True,
            )
            existing = parse_kernel_list(raw)
            if any(r["ref"].split("/")[0].casefold() != owner.casefold() for r in existing):
                raise RuntimeError("Authenticated Kaggle owner differs from prepared metadata")
            if any(r["ref"] == metadata["id"] for r in existing):
                current = command(["kernels", "status", metadata["id"]], retry_read=True)
                if re.search(r"\b(running|queued)\b", current, re.I):
                    raise RuntimeError(
                        "Kernel already active; use --resume with its launch.json; no duplicate submitted"
                    )
            for dataset in metadata["dataset_sources"]:
                check = json.loads(
                    command(["datasets", "status", dataset, "--format", "json"], retry_read=True)
                )
                if check.get("status", "").lower() != "ready":
                    raise RuntimeError("Input dataset not ready: " + dataset)
            state["status"] = "submission_uncertain"
            write_json(receipt, state)
            # Submission is never retried automatically, even for a transport failure.
            output = command(
                [
                    "kernels",
                    "push",
                    "-p",
                    str(kernel_folder),
                    "--accelerator",
                    metadata.get("machine_shape", "NvidiaTeslaT4"),
                    "-t",
                    str(timeout),
                ]
            )
            log(output)
            state.update(requested_kernel=metadata["id"], push_output=output)
            write_json(receipt, state)
            state.update(status="submitted", **submitted_reference(output, owner))
            write_json(receipt, state)
        reference = state["kernel_reference"]
        log("[MONITOR] " + reference + " | receipt=" + str(receipt))
        deadline = time.monotonic() + state["timeout"] + 900
        while time.monotonic() < deadline:
            status = command(["kernels", "status", reference], retry_read=True)
            log("[STATUS] " + status)
            if re.search(r"\b(error|failed|canceled|cancelled)\b", status, re.I):
                state["status"] = "remote_failed"
                raise RuntimeError("Remote job failed; log: https://www.kaggle.com/code/" + state["kernel"])
            if re.search(r"\bcomplete\b", status, re.I):
                break
            time.sleep(state["poll"])
        else:
            raise TimeoutError("Local monitoring timed out; remote job was not canceled")
        returned = receipt.parent / "download"
        log("[DOWNLOAD] " + reference)
        command(["kernels", "output", reference, "-p", str(returned)], retry_read=True)
        log("[VERIFY/COLLECT] " + str(returned))
        count = collect(returned, Path.cwd())
        state.update(status="collected", collected_runs=count)
        write_json(receipt, state)
        log("[DONE] Results in results/zero_shot/; shared artifacts in artifacts/fakeddit_v3/studies/")
        return state
    except BaseException as error:
        state["last_error"] = type(error).__name__ + ": " + str(error)
        write_json(receipt, state)
        log(state["last_error"])
        if state.get("kernel_reference"):
            log(
                "Do not resubmit. Resume: "
                + str(sys.executable)
                + " tools/run_kaggle.py --resume "
                + str(receipt)
            )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel-folder", default=DEFAULT_KERNEL)
    parser.add_argument("--resume")
    parser.add_argument("--poll", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument(
        "--download-timeout",
        type=int,
        default=7200,
        help="Output download timeout in seconds; independent of job timeout",
    )
    parser.add_argument("--new-run", action="store_true", help="Explicitly request a fresh version")
    args = parser.parse_args()
    launch(
        args.kernel_folder,
        resume=args.resume,
        poll=args.poll,
        timeout=args.timeout,
        new_run=args.new_run,
        download_timeout=args.download_timeout,
    )
