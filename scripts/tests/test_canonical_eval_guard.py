"""CPU-only tests with a synthetic TSV. No process, GPU or queue access."""

import hashlib
import json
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
