"""Offline regressions for handoff routing and the historical broken archive link."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import handoff_evidence as evidence
from scripts.check_project_memory import ROOT, handoff_errors, local_errors, shared_files


class MemoryTest(unittest.TestCase):
    def test_links_and_handoff(self):
        self.assertEqual([name for name in shared_files() if not (ROOT / name).is_file()], [])
        for name in ("AGENTS.md", "CLAUDE.md"):
            entry = (ROOT / name).read_text()
            self.assertIn("docs/CURRENT.md", entry)
            self.assertIn("scripts/experiment_harness/canonical_phase.py", entry)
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
        slides = (ROOT / "open-slide/slides/attack-matrix-197/index.tsx").read_text()
        self.assertEqual(handoff_errors(current, slides), [])
        report = (exp / "results/a1star_ablation_simple_264_results.md").read_text()
        self.assertIn("P1、P2 都不過", report)
        self.assertIn("P1、P2 均未過", current)
        self.assertIn("223 終態 unknown", current)
        contract = json.loads((exp / "muqeval_ml_robustness_223_contract.json").read_text())
        design = exp / Path(contract["design_document"]).name
        self.assertEqual(hashlib.sha256(design.read_bytes()).hexdigest(), contract["design_document_sha256"])
        for report in contract["reports"]:
            self.assertIn(Path(report["path"]).name, current)

    def test_wrong_decisions_cannot_hide_behind_valid_keywords(self):
        current = (ROOT / "docs/CURRENT.md").read_text()
        slides = (ROOT / "open-slide/slides/attack-matrix-197/index.tsx").read_text()
        intro, page = slides.split("const PageEnd:", 1)
        self.assertIn("錯音只微降", intro)
        for original, wrong in [
            ("錯音只微降、不到平手帶", "對錯音沒反應"),
            ("<Hi>0.07</Hi>", "<Hi>0.70</Hi>"),
        ]:
            changed = intro + "const PageEnd:" + page.replace(original, wrong, 1)
            self.assertNotEqual(changed, slides)
            self.assertRegex(handoff_errors(current, changed)[0], "^197:")
        for key, original, wrong in [
            ("197", "顯示為下降 0.07", "顯示為下降 0.70"),
            ("197", "CE −0.073", "CE +0.073"),
            ("223", "不要複製", "現在就重新啟動 223。不要複製"),
            ("223", "重啟。", "重啟。現在就重新啟動 223。"),
            ("223", "缺證據就維持 unknown", "現在就重新啟動，缺證據就維持 unknown"),
            ("264", "Arena 差 +0.019", "Arena 差 −0.019"),
            ("264", "Arena 差 +0.019", "Arena 差 +0.018"),
            ("264", "[+0.003, +0.035]", "[−0.003, +0.035]"),
            ("264", "0.161 → 0.103", "0.103 → 0.161"),
            ("223", "禁止據此重跑或接續", "立即重跑"),
            ("223", "先唯讀核對", "直接重啟後再核對"),
            ("264", "僅改 head 不支持跨模型泛化", "支持跨模型泛化"),
            ("264", "零樣本人類對齊上升屬探索結果", "支持跨模型泛化"),
        ]:
            with self.subTest(wrong=wrong):
                changed = current.replace(original, wrong)
                self.assertNotEqual(changed, current)
                errors = handoff_errors(changed, slides)
                self.assertTrue(any(e.startswith(key + ":") for e in errors), errors)

    def test_evidence_drift_and_hold(self):
        current = (ROOT / "docs/CURRENT.md").read_text()
        slides = (ROOT / "open-slide/slides/attack-matrix-197/index.tsx").read_text()
        record, _ = evidence.hold_223()
        evidence.check_research_hold(record["experiment_id"], "inspect_evidence")
        for action in ("register", "launch", "restart", "resume", "unrecognized"):
            with self.assertRaises(PermissionError):
                evidence.check_research_hold(record["experiment_id"], action)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test"
            for key, attr, original, wrong in [
                ("197", "TABLE", "-0.073* 沒反應", "-0.081* 沒反應"),
                ("223", "HOLD", '"inspect_evidence"', '"inspect_evidence", "restart"'),
                ("264", "REPORT", "Arena +0.019 [", "Arena +0.020 ["),
            ]:
                text = getattr(evidence, attr).read_text()
                self.assertIn(original, text)
                path.write_text(text.replace(original, wrong))
                with patch.object(evidence, attr, path):
                    self.assertRegex(handoff_errors(current, slides)[0], "^" + key + ":")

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
