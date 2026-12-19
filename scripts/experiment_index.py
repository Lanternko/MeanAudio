"""Build the versioned experiment inventory. No runtime state is inferred."""

import argparse
import csv
import difflib
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = Path("docs/experiments")
INDEX = Path("docs/EXPERIMENT_INDEX.tsv")
FIELDS = ("source", "role", "experiment_ids", "run_id", "recorded_status",
          "design", "results", "supersedes", "superseded_by", "correction")
# Only explicit historical relationships. A number in a filename could be
# a seed, a row count or even a process ID, not an experiment identifier.
CORRECTIONS = {
    "ce_push_196_contract.json": "196",
    "phase_status.md": "197",
    "results/attack_metric_matrix_197_results.md": "197",
    "results/attack_metric_matrix_197_table2.md": "197",
    "attack_metric_matrix_197_20261117.md": "197",
    "attack_metric_matrix_197_contract.json": "197",
    "muqeval_ml_robustness_223_20261207.md": "223",
    "muqeval_ml_robustness_223_contract.json": "223",
    "a1star_ablation_simple_264_20261217.md": "264",
    "results/a1star_ablation_simple_264_results.md": "264",
    "results/a1star_ablation_simple_264d_cmirm_report.md": "264",
    "taslp_paper_status_and_decisions_20261126.md": "ISMIR",
    "cfg0_mf25_policy_and_quarter_rerun_v1.md": "CFG0",
    "caption_granularity_s1_s2_fair_ablation_contract.json": "CFG0",
}


# Documented repository copies. Never substitute these for runtime reports.
RESULTS = {
    "attack_metric_matrix_197_contract.json": [
        "attack_metric_matrix_197_results.md", "attack_metric_matrix_197_table1.md",
        "attack_metric_matrix_197_table2.md", "attack_metric_matrix_197_summary.json",
    ],
    "muqeval_trades_l2_fulleval_224_contract.json": [
        "muqeval_trades_l2_fulleval_224_summary.json", "muqeval_trades_l2_fulleval_224_table.md",
    ],
    "muqeval_defboth_trades_combo_225_contract.json": ["summary_225.json", "table_225.md"],
    "a1star_ablation_simple_264_20261217.md": [
        "a1star_ablation_simple_264_results.md", "a1star_ablation_simple_264d_cmirm_report.md",
    ],
}


def sources(root, *, untracked=False):
    flags = ["--others", "--exclude-standard"] if untracked else ["--cached"]
    names = subprocess.check_output(
        ["git", "ls-files", "-z", *flags, "--", str(SOURCES)], cwd=root)
    return sorted(Path(os.fsdecode(item)).relative_to(SOURCES).as_posix()
                  for item in names.split(b"\0") if item)


def role(path):
    folder = path.parts[0]
    if folder in ("archive", "history", "schemas"):
        return folder
    if "contract" in path.stem and path.suffix == ".json":
        return "contract"
    if folder == "results":
        return "result"
    if folder == "harn":
        return "harn-evidence"
    if folder == "designs":
        return "design"
    if "policy" in path.stem:
        return "policy-record"
    return "document" if path.suffix == ".md" else "supporting-file"


def render(root, names):
    rows = {}
    known = set(names)
    for name in sorted(known):
        path = root / SOURCES / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or symlinked source: {name}")
        data = json.loads(path.read_bytes()) if path.suffix == ".json" else {}
        if not isinstance(data, dict):
            data = {}
        ids = data.get("experiment_ids", [])
        if not isinstance(ids, list):
            raise ValueError(f"expected experiment_ids array: {name}")
        ids = ids.copy()
        if "experiment_id" in data:
            ids.insert(0, data["experiment_id"])
        prior = data.get("supersedes")
        prior_path = prior.get("contract") if isinstance(prior, dict) else None
        design = ""
        kind = role(Path(name))
        results = ["results/" + path for path in RESULTS.get(name, [])]
        if kind == "contract":
            design = (data.get("design_document") or data.get("design_doc") or "").split("docs/experiments/")[-1]
            if name == "ce_push_196_contract.json" and design == "ce_push_196_20261113.md":
                design = "ce_push_196_20261114.md"
                if hashlib.sha256((root / SOURCES / design).read_bytes()).hexdigest() != data["design_document_sha256"]:
                    raise ValueError("196 design alias no longer matches the registered digest")
            if data.get("results_document"):
                results.append(data["results_document"].split("docs/experiments/")[-1])
        for target in [design, *results]:
            if target and target not in known:
                raise ValueError(f"broken experiment reference: {name} -> {target}")
        rows[name] = dict(
            design=design, results=",".join(dict.fromkeys(results)),
            source=str(SOURCES / name), role=kind,
            experiment_ids=",".join(ids), run_id=data.get("run_id", ""),
            recorded_status=data.get("status", ""),
            supersedes=prior_path.split("docs/experiments/")[-1] if prior_path else "",
            correction=CORRECTIONS.get(name, ""),
        )
    for name, row in rows.items():
        prior = row["supersedes"]
        if prior:
            if prior not in rows or prior == name:
                raise ValueError(f"invalid predecessor for {name}: {prior}")
            previous = rows[prior]
            previous["superseded_by"] = ",".join(filter(None, [previous.get("superseded_by"), name]))
        seen = {name}
        while prior:
            if prior in seen or prior not in rows:
                raise ValueError(f"broken succession chain: {name}")
            seen.add(prior)
            prior = rows[prior]["supersedes"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows.values():
        writer.writerow({key: row.get(key) or "-" for key in FIELDS})
    return buf.getvalue()


def check_index(root=ROOT, *, strict=False):
    names = sources(root)
    expected = render(root, names)
    actual = (root / INDEX).read_text() if (root / INDEX).is_file() else ""
    extra = sources(root, untracked=True)
    print(f"Experiment inventory: {len(names)} tracked sources, {len(extra)} untracked (local only)")
    errors = []
    if extra and strict:
        errors.extend(f"untracked source: {path}" for path in extra)
    if expected != actual:
        diff = difflib.unified_diff(actual.splitlines(), expected.splitlines(), n=0)
        errors.append("stale experiment inventory: run python scripts/experiment_index.py --write")
        errors.extend(list(diff)[:14])
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="regenerate from Git-tracked source paths")
    mode.add_argument("--strict", action="store_true", help="also reject any untracked experiment files")
    args = parser.parse_args()
    if args.write:
        (ROOT / INDEX).write_text(render(ROOT, sources(ROOT)))
    else:
        errors = check_index(strict=args.strict)
        if errors:
            raise SystemExit("\n".join(errors))
