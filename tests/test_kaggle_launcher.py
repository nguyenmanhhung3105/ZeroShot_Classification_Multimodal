import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).parents[1]


class LauncherTests(unittest.TestCase):
    def load(self):
        with patch.object(sys, "path", [str(REPO / "tools"), *sys.path]):
            return runpy.run_path(str(REPO / "tools/run_kaggle.py"))

    def test_parser_only_accepts_explicit_empty_search_or_valid_references(self):
        parse = self.load()["parse_kernel_list"]
        for raw in ["Not found\n", "[]", "No kernels found."]:
            self.assertEqual(parse(raw), [])
        self.assertEqual(parse('[{"ref":"owner/job"}]'), [{"ref": "owner/job"}])
        for raw in [
            "",
            "401 unauthorized",
            "<html>error</html>",
            "{}",
            "[{}]",
            '[{"ref":null}]',
            '[{"ref":"invalid"}]',
            "Next Page Token = X\n[]",
        ]:
            with self.subTest(raw=raw), self.assertRaises(RuntimeError):
                parse(raw)

    def test_push_reference_uses_actual_url_and_validates_owner(self):
        parse = self.load()["submitted_reference"]
        output = (
            "Your title does not resolve to the specified id. "
            "Kernel version 1 successfully pushed. Please check progress at "
            "https://www.kaggle.com/code/owner/actual-title-slug"
        )
        self.assertEqual(parse(output, "owner")["kernel_reference"], "owner/actual-title-slug/1")
        for url in [
            "https://www.kaggle.com/owner/actual-title-slug",
            "https://kaggle.com/owner/actual-title-slug",
        ]:
            actual = "Kernel version 2 successfully pushed. Please check progress at " + url
            self.assertEqual(parse(actual, "owner")["kernel_reference"], "owner/actual-title-slug/2")
        for bad in [
            output.replace("/owner/", "/someone-else/"),
            "Kernel version 1 successfully pushed",
            "https://www.kaggle.com/code/owner/job",
        ]:
            with self.assertRaises(RuntimeError):
                parse(bad, "owner")

    def test_one_command_quota_push_pinned_monitor_collect_and_resume(self):
        module = self.load()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "kaggle").touch()
            kernel = root / "kernel"
            kernel.mkdir()
            (kernel / "kernel-metadata.json").write_text(
                json.dumps(
                    dict(id="owner/job", dataset_sources=["owner/data"], machine_shape="NvidiaTeslaT4")
                )
            )
            calls = []
            timeouts = []
            statuses = iter(["queued", "complete", "complete"])

            def command(args, **kwargs):
                calls.append(args[1:])
                timeouts.append((args[1:3], kwargs["timeout"]))
                key = args[1:3]
                text = (
                    "GPU remaining 30h"
                    if args[1:] == ["quota"]
                    else "Not found"
                    if key == ["kernels", "list"]
                    else '{"status":"ready"}'
                    if key == ["datasets", "status"]
                    else "Kernel version 3 successfully pushed. Please check progress at https://www.kaggle.com/code/owner/actual-job"
                    if key == ["kernels", "push"]
                    else next(statuses)
                    if key == ["kernels", "status"]
                    else "download complete"
                )
                return subprocess.CompletedProcess(args, 0, text, "")

            previous = Path.cwd()
            try:
                os.chdir(root)
                with (
                    patch.object(sys, "executable", str(root / "python")),
                    patch("subprocess.run", side_effect=command),
                    patch("time.sleep"),
                    patch.dict(module["launch"].__globals__, collect=lambda *a: 11),
                ):
                    result = module["launch"](kernel, download_timeout=1234)
                    self.assertEqual(result["status"], "collected")
                    self.assertIn((["kernels", "output"], 1234), timeouts)
                    self.assertTrue(all(t == 600 for a, t in timeouts if a != ["kernels", "output"]))
                    self.assertEqual(calls[0], ["quota"])
                    self.assertEqual(sum(c[:2] == ["kernels", "push"] for c in calls), 1)
                    self.assertTrue(
                        all(c[2] == "owner/actual-job/3" for c in calls if c[:2] == ["kernels", "status"])
                    )
                    receipt = next(root.glob("artifacts/fakeddit_v3/kaggle_launches/*/launch.json"))
                    module["launch"](resume=receipt)
                    self.assertEqual(sum(c[:2] == ["kernels", "push"] for c in calls), 1)
            finally:
                os.chdir(previous)

    def test_quota_failure_prevents_submission(self):
        module = self.load()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "kaggle").touch()
            (root / "kernel-metadata.json").write_text(json.dumps(dict(id="owner/job")))
            previous = Path.cwd()
            try:
                os.chdir(root)
                with (
                    patch.object(sys, "executable", str(root / "python")),
                    patch(
                        "subprocess.run",
                        return_value=subprocess.CompletedProcess([], 1, "", "401 unauthorized"),
                    ) as run,
                ):
                    with self.assertRaises(RuntimeError):
                        module["launch"](root)
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(run.call_args.args[0][1:], ["quota"])
            finally:
                os.chdir(previous)

    def test_normal_command_recovers_latest_short_url_receipt_without_pushing(self):
        module = self.load()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "kaggle").touch()
            (root / "kernel-metadata.json").write_text(json.dumps(dict(id="owner/job")))
            receipts = root / "artifacts/fakeddit_v3/kaggle_launches"
            for stamp, body in [
                (
                    "001",
                    dict(
                        status="submitted",
                        kernel="owner/job",
                        kernel_reference="owner/job/1",
                        poll=20,
                        timeout=60,
                    ),
                ),
                (
                    "002",
                    dict(
                        status="submission_uncertain",
                        kernel="owner/job",
                        poll=20,
                        timeout=60,
                        push_output="Kernel version 2 successfully pushed. https://www.kaggle.com/owner/job",
                    ),
                ),
            ]:
                p = receipts / stamp
                p.mkdir(parents=True)
                (p / "launch.json").write_text(json.dumps(body))
            calls = []
            statuses = iter(
                [
                    subprocess.CompletedProcess([], 1, "", "403 Cannot access kernel"),
                    subprocess.CompletedProcess([], 0, "complete", ""),
                ]
            )

            def command(args, **kwargs):
                calls.append(args[1:])
                if args[1:3] == ["kernels", "status"]:
                    return next(statuses)
                return subprocess.CompletedProcess(args, 0, "quota" if args[1:] == ["quota"] else "", "")

            previous = Path.cwd()
            try:
                os.chdir(root)
                with (
                    patch.object(sys, "executable", str(root / "python")),
                    patch("subprocess.run", side_effect=command),
                    patch("time.sleep"),
                    patch.dict(module["launch"].__globals__, collect=lambda *a: 11),
                ):
                    result = module["launch"](root)
                    self.assertEqual(result["kernel_reference"], "owner/job/2")
                    self.assertFalse(any(c[:2] == ["kernels", "push"] for c in calls))
                    module["launch"](root)
                    self.assertTrue(
                        all(c[2] == "owner/job/2" for c in calls if c[:2] == ["kernels", "status"])
                    )
            finally:
                os.chdir(previous)

    def test_active_kernel_and_uncertain_push_never_trigger_a_second_submission(self):
        module = self.load()
        for active in [True, False]:
            with self.subTest(active=active), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                (root / "kaggle").touch()
                (root / "kernel-metadata.json").write_text(
                    json.dumps(dict(id="owner/job", dataset_sources=[]))
                )
                calls = []

                def command(args, active=active, calls=calls, **kwargs):
                    calls.append(args[1:])
                    key = args[1:3]
                    text = (
                        "GPU quota"
                        if args[1:] == ["quota"]
                        else json.dumps([dict(ref="owner/job")])
                        if key == ["kernels", "list"] and active
                        else "[]"
                        if key == ["kernels", "list"]
                        else "running"
                        if key == ["kernels", "status"]
                        else "Response without confirmed version"
                    )
                    return subprocess.CompletedProcess(args, 0, text, "")

                previous = Path.cwd()
                try:
                    os.chdir(root)
                    with (
                        patch.object(sys, "executable", str(root / "python")),
                        patch("subprocess.run", side_effect=command),
                    ):
                        with self.assertRaises(RuntimeError):
                            module["launch"](root)
                    pushes = sum(c[:2] == ["kernels", "push"] for c in calls)
                    self.assertEqual(pushes, 0 if active else 1)
                    receipt = next(root.glob("artifacts/fakeddit_v3/kaggle_launches/*/launch.json"))
                    state = json.loads(receipt.read_text())
                    self.assertFalse(state.get("kernel_reference"))
                    if not active:
                        self.assertEqual(state["status"], "submission_uncertain")
                finally:
                    os.chdir(previous)
