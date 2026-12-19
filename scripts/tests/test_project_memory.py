"""Offline regressions for handoff routing and the historical broken archive link."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_project_memory import ROOT, local_errors, shared_files


class MemoryTest(unittest.TestCase):
    def test_links_and_handoff(self):
        self.assertEqual([name for name in shared_files() if not (ROOT / name).is_file()], [])
        for name in ("AGENTS.md", "CLAUDE.md"):
            self.assertIn("docs/CURRENT.md", (ROOT / name).read_text())
        current = (ROOT / "docs/CURRENT.md").read_text()
        exp = ROOT / "docs/experiments"
        decisions = (exp / "taslp_paper_status_and_decisions_20261126.md").read_text()
        for text in (current, decisions):
            self.assertIn("IEEE TASLP", text)
            self.assertIn("2027 年 2 月", text)
        table = (exp / "results/attack_metric_matrix_197_table2.md").read_text()
        row = next(line for line in table.splitlines() if "全部錯音高 | 變差 | combined" in line)
        self.assertTrue(row.split("|")[6].strip().startswith("-0.073"))
        self.assertIn("−0.073", current)
        self.assertIn("錯音只微降", (ROOT / "open-slide/slides/attack-matrix-197/index.tsx").read_text())
        report = (exp / "results/a1star_ablation_simple_264_results.md").read_text()
        self.assertIn("P1、P2 都不過", report)
        self.assertIn("P1、P2 均未過", current)
        self.assertIn("223 終態 unknown", current)
        contract = json.loads((exp / "muqeval_ml_robustness_223_contract.json").read_text())
        design = exp / Path(contract["design_document"]).name
        self.assertEqual(hashlib.sha256(design.read_bytes()).hexdigest(), contract["design_document_sha256"])
        for report in contract["reports"]:
            self.assertIn(Path(report["path"]).name, current)

    def test_archive_truncation_and_missing_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = Path(tmp)
            (memory / "MEMORY.md").write_text("[archive](MEMORY_ARCHIVE.md)")
            archive = memory / "MEMORY_ARCHIVE.md"
            (memory / "a.md").touch()
            (memory / "b.md").touch()
            archive.write_text("[a](a…\n[b](b.md)")
            errors = local_errors(memory)
            self.assertTrue(any("truncated" in msg for msg in errors))
            self.assertTrue(any("unindexed" in msg for msg in errors))
            archive.write_text("[a](a.md)\n[b](b.md)")
            self.assertEqual(local_errors(memory), [])
