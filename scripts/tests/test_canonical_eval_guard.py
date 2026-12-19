"""CPU-only tests with a synthetic TSV. No process, GPU or queue access."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.eval import check_canonical_eval as guard


class CanonicalGuardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tsv = Path(tmp.name) / "test.tsv"
        self.tsv.write_bytes(b"id\tcaption\n1\ttest\n")
        sha = hashlib.sha256(self.tsv.read_bytes()).hexdigest()
        pin = patch.object(guard, "MUSICCAPS_SHA256", sha)
        pin.start()
        self.addCleanup(pin.stop)
        policy = json.loads(guard.POLICY.read_text())
        label = "test_cfg3_fidelity8"
        output = f"/run/{label}/audio"
        self.argv = [
            "/venv/bin/python", str(guard.ROOT / "eval.py"), "--model_path", "/model",
            "--tsv", str(self.tsv), "--output", output, "--use_meanflow", "--num_steps",
            "25", "--seed", "42", "--cfg_strength", "3", "--negative_prompt",
            policy["protocol"]["negative_prompt"], "--no_text_attention_mask",
            "--full_precision", "--no_q",
        ]
        self.manifest = dict(
            label=label, protocol_id=policy["protocol_id"], protocol=policy["protocol"],
            tsv=str(self.tsv), tsv_sha256=sha, checkpoint="/model", output=output,
            argv=self.argv.copy(),
        )

    def test_registration_and_prelaunch(self):
        self.assertEqual(guard.check_command(self.manifest, self.argv), tuple(self.argv))
        with self.assertRaises(ValueError):
            guard.check_command(self.manifest, self.argv + ["--use_rope"])
        self.tsv.write_text("changed")
        with self.assertRaises(ValueError):
            guard.check_command(self.manifest, self.argv)

    def test_drift_at_registration(self):
        for old, new in [
            ("3", "0"), ("3", "4.5"), ("25", "24"), ("42", "43"),
            (self.manifest["protocol"]["negative_prompt"], "noisy"),
            ("--full_precision", None), ("--use_meanflow", None),
            ("--no_text_attention_mask", None), ("--no_q", None),
        ]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                argv = [new if x == old else x for x in self.argv if new or x != old]
                guard.check_command(dict(self.manifest, argv=argv), argv)
        for extra in [["--cfg_strength", "0"], ["--quality_level", "9"], ["--cfg=0"]]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                argv = self.argv + extra
                guard.check_command(dict(self.manifest, argv=argv), argv)

    def test_label_protocol_and_duplicate_keys(self):
        with self.assertRaises(ValueError):
            guard.check_command(dict(self.manifest, label="test_cfg3_neg"), self.argv)
        self.manifest["protocol"]["unique_ids"] = 5520
        with self.assertRaises(ValueError):
            guard.check_command(self.manifest, self.argv)
        with self.assertRaises(ValueError):
            json.loads('{"argv": [], "argv": []}', object_pairs_hook=guard.unique_keys)

    def prepare_harn(self):
        self.root = self.tsv.parent
        self.root.chmod(0o700)
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.write_bytes(b"test weights")
        self.out = self.root / self.manifest["label"] / "audio"
        self.argv[0] = sys.executable
        self.argv[self.argv.index("--model_path") + 1] = str(self.checkpoint)
        self.argv[self.argv.index("--output") + 1] = str(self.out)
        self.manifest.update(
            runtime_root=str(self.root), output=str(self.out),
            report=str(self.out.parent / "report.json"), checkpoint=str(self.checkpoint),
            checkpoint_sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
            argv=self.argv,
        )
        self.command = dict(action_id="generate", argv=self.argv,
                            working_directory=str(guard.ROOT), environment={"CUDA_VISIBLE_DEVICES": "0"})
        self.contract = dict(schema_bundle_id="harn-schema-v1", experiment_id="test",
                             run_id="offline", commands=[self.command])
        self.args = (self.root / "contract.json", self.root / "manifest.json", "generate")
        self.write_harn()

    def write_harn(self):
        self.args[0].write_text(json.dumps(self.contract))
        self.args[1].write_text(json.dumps(self.manifest))

    @patch("scripts.experiment_harness.canonical_generation.subprocess.Popen")
    def test_new_harn_rechecks_before_spawn(self, spawn):
        from scripts.experiment_harness import canonical_generation as harn

        self.prepare_harn()
        digest = harn.register_generation(*self.args)
        def launch(argv, authorize):
            return harn.launch_generation(*self.args, argv, registered_digest=digest,
                                          authorize=authorize)

        for denied in (False, None, "approved"):
            with self.assertRaises(PermissionError):
                launch(self.argv, lambda _: denied)
        def approve(observed):
            return observed == digest

        with self.assertRaises(ValueError):
            launch(self.argv + ["--cfg_strength", "0"], approve)
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            launch(self.argv, approve)
        self.root.chmod(0o700)
        self.out.mkdir(parents=True)
        with self.assertRaises(ValueError):
            launch(self.argv, approve)
        self.out.rmdir()
        report = Path(self.manifest["report"])
        report.touch()
        with self.assertRaises(ValueError):
            launch(self.argv, approve)
        report.unlink()
        self.out.symlink_to(self.root / "missing", target_is_directory=True)
        with self.assertRaises(ValueError):
            launch(self.argv, approve)
        self.out.unlink()
        for path in (self.tsv, self.checkpoint):
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                launch(self.argv, approve)
            path.write_bytes(original)

        def change_during_authorization(_):
            self.args[1].write_text(json.dumps(self.manifest, indent=2))
            return True
        with self.assertRaises(ValueError):
            launch(self.argv, change_during_authorization)
        with self.assertRaises(ValueError):
            launch(self.argv, approve)
        self.write_harn()
        spawn.assert_not_called()
        launch(self.argv, approve)
        spawn.assert_called_once_with(tuple(self.argv), cwd=str(guard.ROOT),
                                      env={"CUDA_VISIBLE_DEVICES": "0"},
                                      shell=False, start_new_session=True)

    @patch("scripts.experiment_harness.canonical_generation.subprocess.Popen")
    def test_harn_rejects_invalid_registration(self, spawn):
        from scripts.experiment_harness import canonical_generation as harn

        self.prepare_harn()
        for flag, value in [("--cfg_strength", "0"), ("--cfg_strength", "4.5"),
                            ("--negative_prompt", "noisy"), ("--seed", "0")]:
            pos = self.argv.index(flag) + 1
            original = self.argv[pos]
            self.argv[pos] = value
            self.write_harn()
            with self.subTest(flag=flag, value=value), self.assertRaises(ValueError):
                harn.register_generation(*self.args)
            self.argv[pos] = original
        # An independently supplied digest cannot waive the launch-time guard.
        self.argv[self.argv.index("--cfg_strength") + 1] = "0"
        self.write_harn()
        digest, _, _ = harn._load(*self.args)
        with self.assertRaisesRegex(ValueError, "cfg_strength"):
            harn.launch_generation(*self.args, self.argv, registered_digest=digest,
                                   authorize=lambda observed: observed == digest)
        self.argv[self.argv.index("--cfg_strength") + 1] = "3"
        self.command["argv"] = self.argv + ["--debug"]
        self.write_harn()
        with self.assertRaises(ValueError):
            harn.register_generation(*self.args)
        spawn.assert_not_called()
