"""HARN v1 registration to real CPU-only child. No live queue, GPU or network."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.eval import check_canonical_eval as guard
from scripts.handoff_evidence import HELD_EXPERIMENT
from scripts.experiment_harness.canonical_phase import CanonicalPhase
from scripts.experiment_harness.runtime_binding import sha256_file
from scripts.tests import selftest_experiment_harness_schemas as fixture


# This file only exists inside the test's temporary command root. It never
# imports MeanAudio, torch or GPU libraries. The production eval.py is untouched.
CPU_PROBE = """
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json, sys
from pathlib import Path
args = sys.argv[1:]
target = Path(args[args.index('--output') + 1])
target.mkdir(parents=True, exist_ok=False)
(target / 'probe.json').write_text(json.dumps({'args': args, 'cwd': os.getcwd()}))
"""


class CanonicalPhaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.script = self.root / "eval.py"
        self.script.write_text(CPU_PROBE)
        tsv = self.root / "fixture.tsv"
        tsv.write_text("id\tcaption\n" + "".join(f"{i}\ttest\n" for i in range(5521)))
        ckpt = self.root / "fixture.pth"
        ckpt.write_bytes(b"CPU fixture only")
        for name, value in [("ROOT", self.root), ("MUSICCAPS_SHA256", sha256_file(tsv))]:
            override = patch.object(guard, name, value)
            override.start()
            self.addCleanup(override.stop)
        policy = json.loads(guard.POLICY.read_text())
        label = "fixture_cfg3_fidelity8"
        self.output = self.root / label / "audio"
        report = self.root / label / "report.json"
        self.argv = [
            sys.executable, str(self.script), "--tsv", str(tsv), "--model_path", str(ckpt),
            "--output", str(self.output), "--use_meanflow", "--num_steps", "25",
            "--cfg_strength", "3", "--negative_prompt", policy["protocol"]["negative_prompt"],
            "--seed", "42", "--full_precision", "--no_text_attention_mask", "--no_q",
        ]
        self.manifest = dict(
            label=label, protocol_id=policy["protocol_id"], protocol=policy["protocol"],
            runtime_root=str(self.root), argv=self.argv, output=str(self.output), report=str(report),
            checkpoint=str(ckpt), checkpoint_sha256=sha256_file(ckpt),
            tsv=str(tsv), tsv_sha256=sha256_file(tsv),
        )
        self.manifest_path = self.root / "manifest.json"
        self.bundle = fixture.make_bundle()
        contract, preflight, ledger, queue = self.bundle
        contract["commands"][0].update(
            argv=self.argv, working_directory=str(self.root), environment={"CUDA_VISIBLE_DEVICES": "0"})
        contract["phases"][0].update(
            phase_id="generate", output_paths=[str(self.output), str(report)],
            input_artifacts=[dict(path=str(path), sha256=sha256_file(path)) for path in (tsv, ckpt)])
        contract["phases"][0]["input_artifacts"].append({"path": str(self.manifest_path)})
        contract["corpus"]["source_artifacts"] = contract["phases"][0]["input_artifacts"][:1]
        contract["filesystems"][0]["path"] = preflight["storage"][0]["path"] = str(self.root)
        ledger["events"] = ledger["events"][:2]
        self.entry = queue["entries"][0]
        self.entry.update(status="ready", terminal_notification_status="not_applicable")
        self.persist()

    def persist(self):
        self.manifest_path.write_text(json.dumps(self.manifest))
        contract, preflight, _, _ = self.bundle
        contract["phases"][0]["input_artifacts"][-1]["sha256"] = sha256_file(self.manifest_path)
        contract["bindings"]["command_set_sha256"] = hashlib.sha256(
            json.dumps(contract["commands"], sort_keys=True).encode()).hexdigest()
        preflight["approval_evidence"]["bindings"].update(contract["bindings"])
        paths = fixture.write_bundle(self.root, self.bundle)
        self.phase = CanonicalPhase(*paths, self.manifest_path, "run")

    def activate(self):
        self.entry.update(status="active", assigned_resource={"resource_type": "gpu", "resource_id": "0"})
        self.bundle[2]["events"].append(fixture.ledger_event(3, "resources_acquired"))
        self.persist()

    def test_registration_restart_launch_and_duplicate_hold(self):
        # Test-owned durable record substitutes for the host approval store.
        store = self.root / "approved"
        store.write_text(self.phase.register())
        self.activate()  # rebuild the phase object and reload documents
        digest = store.read_text()
        live = Mock(side_effect=lambda observed: observed == store.read_text())
        self.assertEqual(self.script.read_text(), CPU_PROBE)
        self.assertEqual(guard.ROOT, self.root)
        with self.phase.launch(registered_digest=digest, authorize=live) as child:
            self.assertEqual(child.wait(timeout=10), 0)
        live.assert_called_once_with(digest)
        receipt = json.loads((self.output / "probe.json").read_text())
        self.assertEqual(receipt, {"args": self.argv[2:], "cwd": str(self.root)})
        with patch("subprocess.Popen") as spawn:
            with self.assertRaisesRegex(ValueError, "stale"):
                self.phase.launch(registered_digest=digest, authorize=live)
            spawn.assert_not_called()

    @patch("subprocess.Popen")
    def test_fail_closed(self, spawn):
        digest = self.phase.register()
        authorize = Mock(return_value=True)

        def launch():
            self.phase.launch(registered_digest=digest, authorize=authorize)

        with self.assertRaisesRegex(ValueError, "eligible"):
            launch()
        self.activate()
        self.bundle[2]["events"].append(fixture.ledger_event(4, "experiment_started"))
        self.persist()
        with self.assertRaisesRegex(ValueError, "replay"):
            launch()
        self.bundle[2]["events"].pop()
        self.entry["assigned_resource"]["resource_id"] = "1"
        self.persist()
        with self.assertRaisesRegex(ValueError, "GPU"):
            launch()
        self.entry["assigned_resource"]["resource_id"] = "0"
        self.persist()
        with self.phase.ledger.open("a") as f:
            f.write(" ")
        with self.assertRaisesRegex(ValueError, "ledger_binding"):
            launch()
        self.persist()
        authorize.assert_not_called()
        authorize.return_value = False
        with self.assertRaises(PermissionError):
            launch()
        authorize.return_value = True

        def modify_queue(_):
            with self.phase.queue.open("a") as f:
                f.write(" ")
            return True

        authorize.side_effect = modify_queue
        with self.assertRaisesRegex(ValueError, "changed"):
            launch()
        self.persist()
        authorize.side_effect = None
        self.argv[self.argv.index("--cfg_strength") + 1] = "0"
        self.persist()
        with self.assertRaisesRegex(ValueError, "binding"):
            launch()
        spawn.assert_not_called()
        self.assertFalse(self.output.exists())

    @patch("subprocess.Popen")
    def test_registration_requires_phase_bindings(self, spawn):
        self.bundle[0]["phases"][0]["input_artifacts"][0]["sha256"] = "0" * 64
        self.persist()
        with self.assertRaisesRegex(ValueError, "manifest inputs"):
            self.phase.register()
        spawn.assert_not_called()

    @patch("subprocess.Popen")
    def test_held_identity_cannot_be_registered(self, spawn):
        contract, preflight, ledger, _ = self.bundle
        for doc in (contract, preflight, preflight["approval_evidence"], ledger, self.entry):
            doc["experiment_id"] = HELD_EXPERIMENT
        self.persist()
        with self.assertRaisesRegex(PermissionError, "223: unknown"):
            self.phase.register()
        spawn.assert_not_called()

    @patch("subprocess.Popen")
    def test_reject_noncanonical_registration(self, spawn):
        for flag, wrong in [("--cfg_strength", "0"), ("--cfg_strength", "4.5"),
                            ("--negative_prompt", "noisy"), ("--seed", "1")]:
            pos = self.argv.index(flag) + 1
            original = self.argv[pos]
            self.argv[pos] = wrong
            self.persist()
            with self.subTest(flag=flag, wrong=wrong), self.assertRaisesRegex(ValueError, flag):
                self.phase.register()
            self.argv[pos] = original
        spawn.assert_not_called()
