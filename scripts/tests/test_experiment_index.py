"""Offline inventory regressions. Test only a disposable repository for mutations."""

import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import experiment_index as index


class InventoryTest(unittest.TestCase):
    def test_every_versioned_source_and_successor(self):
        self.assertEqual(index.check_index(), [])
        with (index.ROOT / index.INDEX).open() as stream:
            records = list(csv.DictReader(stream, delimiter="\t"))
        by_name = {row["source"]: row for row in records}
        self.assertEqual(len(records), len(by_name))
        expected = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "docs/experiments/"], cwd=index.ROOT,
        ).decode().rstrip("\0").split("\0")
        self.assertEqual(set(expected), set(by_name))
        for k in (3, 5):
            base = f"caption2p0_full_k{k}_s2q"
            old, new = base + "_contract.json", base + "_cfg0_contract.json"
            self.assertEqual(by_name[f"docs/experiments/{old}"]["superseded_by"], new)
            self.assertEqual(by_name[f"docs/experiments/{new}"]["supersedes"], old)
        for name, row in by_name.items():
            if name.endswith(".json"):
                data = json.loads((index.ROOT / name).read_bytes())
                if isinstance(data, dict):
                    ids = list(data.get("experiment_ids", []))
                    if "experiment_id" in data:
                        ids.append(data["experiment_id"])
                    self.assertCountEqual(ids, [] if row["experiment_ids"] == "-"
                                          else row["experiment_ids"].split(","))
        corrections = (index.ROOT / "docs/CORRECTIONS.md").read_text().splitlines()
        for name, key in index.CORRECTIONS.items():
            self.assertIn(f"## {key}", corrections)
            self.assertEqual(by_name[f"docs/experiments/{name}"]["correction"], key)

    def test_new_result_missing_row_and_changed_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True)

            git("init", "-q")
            folder = root / index.SOURCES
            (folder / "results").mkdir(parents=True)
            contract = folder / "example_contract.json"
            contract.write_text('{"experiment_id":"first"}')
            git("add", "--", str(contract))
            inventory = root / index.INDEX
            inventory.write_text(index.render(root, index.sources(root)))
            self.assertEqual(index.check_index(root), [])
            result = folder / "results/example.md"
            result.write_text("# New result")
            self.assertTrue(index.check_index(root, strict=True))
            git("add", "--", str(result))
            self.assertTrue(index.check_index(root))
            inventory.write_text(index.render(root, index.sources(root)))
            self.assertEqual(index.check_index(root, strict=True), [])
            contract.write_text('{"experiment_id":"second"}')
            self.assertTrue(index.check_index(root))
            contract.write_text('{"supersedes":{"contract":"missing_contract.json"}}')
            with self.assertRaisesRegex(ValueError, "invalid predecessor"):
                index.check_index(root)
            contract.write_text('{"supersedes":{"contract":"example_contract.json"}}')
            with self.assertRaises(ValueError):
                index.check_index(root)
