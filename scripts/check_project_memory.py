"""Read-only link, handoff and optional local memory coverage checks."""

import argparse
import re
import subprocess
from pathlib import Path

if __package__:
    from . import handoff_evidence as evidence
    from .experiment_index import check_index
else:
    import handoff_evidence as evidence
    from experiment_index import check_index

ROOT = Path(__file__).resolve().parents[1]
ENTRY = (
    "docs/CORRECTIONS.md", "AGENTS.md", "CLAUDE.md", "STRUCTURE.md", "docs/CURRENT.md",
    "docs/RESEARCH_INDEX.md", "docs/MODEL_NOTES.md", "docs/experiments/README.md",
)
LINK = re.compile(r"\]\(([^)\n]+)\)")
CODE_PATH = re.compile(r"`((?:docs|research|scripts)/[\w./-]+\.(?:md|json|py|sh))`")


def shared_files():
    paths = {ROOT / name for name in ENTRY}
    paths.update(ROOT / name for name in (
        "scripts/experiment_harness/canonical_phase.py", "scripts/tests/test_canonical_phase.py",
        "scripts/tests/selftest_experiment_harness_schemas.py", "scripts/validate_experiment_harness_documents.py",
        "scripts/handoff_evidence.py", "docs/hold_223.json",
        "scripts/experiment_index.py", "docs/EXPERIMENT_INDEX.tsv",
        "scripts/tests/test_experiment_index.py", "scripts/experiment_harness/canonical_generation.py",
        "scripts/check_project_memory.py", "scripts/tests/test_canonical_eval_guard.py",
        "scripts/tests/test_project_memory.py", "eval.py",
        "docs/experiments/phase_status.md", "scripts/eval/run_muqeval_trades_l2_fulleval_224.py",
        "scripts/eval/run_muqeval_defboth_trades_combo_225.py",
    ))
    for name in ENTRY:
        page = ROOT / name
        text = page.read_text()
        for link in LINK.findall(text):
            if not link.startswith(("http:", "https:", "#")):
                paths.add((page.parent / link.split("#")[0]).resolve())
        paths.update(ROOT / name for name in CODE_PATH.findall(text))
    return {str(p.relative_to(ROOT)) for p in paths}


def handoff_errors(current, slides):
    """Check the decision at its point of use, not a keyword elsewhere."""
    errors = []
    sections = re.split(r"^## ", current, flags=re.M)

    def section(heading):
        matches = [part for part in sections if part.startswith(heading + "\n")]
        return matches[0][len(heading):].strip() if len(matches) == 1 else ""

    try:
        delta, display = evidence.ce_197(evidence.TABLE.read_text())
        raw = f"{delta:.3f}".replace("-", "−")
        paper = section("論文與簡報")
        line = [s for s in paper.splitlines() if s.startswith("- **197 MIDI")]
        if (len(line) != 1 or f"combined 列，CE {raw}，微降且在平手帶內" not in line[0]
                or f"顯示為下降 {display}。" not in line[0] or "錯音全盲" in paper):
            errors.append("197: combined CE value or rounded display differs from table 2")
        pages = re.findall(r"^const PageEnd: Page = .*?^\);", slides, re.M | re.S)
        lines = [s for page in pages for s in page.splitlines() if "錯音" in s]
        expected = f"錯音只微降、不到平手帶</B>：MIDI 全部錯音，CE 只降 <Hi>{display}</Hi>"
        if len(pages) != 1 or len(lines) != 1 or expected not in lines[0]:
            errors.append("197: PageEnd differs from table 2")
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        errors.append(f"197: {exc}")

    try:
        # Compare the entire operational block. A list of forbidden verbs cannot
        # cover paraphrases or catch a contradictory sentence after a valid one.
        block, marker, _ = section("223–225 跨主機證據").partition("\n\n| 後續研究 |")
        expected = evidence.hold_paragraphs()
        outside = current.replace(expected, "", 1).replace("## 223–225 跨主機證據", "", 1)
        if (not marker or block != expected
                or re.search(r"(?<![.0-9])223(?![0-9])", outside)):
            errors.append("223: handoff conflicts with the evidence-only hold")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"223: {exc}")

    try:
        comparison = evidence.comparison_264(evidence.REPORT.read_text())
        results = section("264 的結論與限制")
        required = (
            "Base_ME4 相對 E_only 在 fresh 區塊的 " + comparison.claim() + "四項簡化門檻通過。",
            "Part D 已有結果，CMI-RM 的 P1、P2 均未過",
            "僅改 head 不支持跨模型泛化。", "零樣本人類對齊上升屬探索結果",
        )
        if (any(results.count(item) != 1 for item in required)
                or re.search(r"(?<!不)支持跨模型泛化|Part D (尚未|未跑)", results)):
            errors.append("264: paired estimate, CI, flip rates or transfer conclusion differs")
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        errors.append(f"264: {exc}")
    return errors


def local_errors(memory):
    """Follow the three index levels, including only single-line Markdown links."""
    errors = []
    files = set(memory.glob("*.md"))
    seen = set()
    pending = [memory / "MEMORY.md"]
    while pending:
        page = pending.pop()
        if page in seen:
            continue
        seen.add(page)
        if not page.is_file():
            errors.append(f"missing index {page.name}")
            continue
        for number, line in enumerate(page.read_text().splitlines(), 1):
            links = LINK.findall(line)
            if line.count("](") != len(links):
                errors.append(f"truncated link in {page.name} line {number}")
            for link in links:
                if link.startswith(("https:", "http:", "#")):
                    continue
                target = (memory / link.split("#")[0]).resolve()
                if not target.is_file():
                    errors.append(f"broken link in {page.name} line {number}")
                elif target.parent == memory and target.suffix == ".md":
                    if target.name.startswith("MEMORY_"):
                        pending.append(target)
                    else:
                        seen.add(target)
    if files - seen:
        errors.append(f"{len(files - seen)} unindexed local notes")
    print(f"Local Markdown reachable: {len(files & seen)}/{len(files)} including indexes")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-sources", action="store_true", help="reject untracked experiment files")
    parser.add_argument("--head", action="store_true", help="also compare shared files with Git HEAD")
    parser.add_argument("--memory", type=Path, help="optional local Claude project memory directory")
    args = parser.parse_args()
    paths = shared_files()
    errors = [f"missing: {name}" for name in sorted(paths) if not (ROOT / name).is_file()]
    if not errors:
        errors.extend(handoff_errors(
            (ROOT / "docs/CURRENT.md").read_text(),
            (ROOT / "open-slide/slides/attack-matrix-197/index.tsx").read_text(),
        ))
    print(f"Shared files checked: {len(paths)}")
    errors.extend(check_index(ROOT, strict=args.strict_sources))
    if args.head:
        def git(*cmd):
            return subprocess.check_output(["git", *cmd], cwd=ROOT).decode().splitlines()

        tracked = set(git("ls-tree", "-r", "--name-only", "HEAD"))
        changed = set(git("diff", "--name-only", "HEAD", "--", "docs/experiments", *sorted(paths)))
        paths.update(name for name in changed if name.startswith("docs/experiments/"))
        errors.extend(f"absent in HEAD: {name}" for name in sorted(paths - tracked))
        errors.extend(f"differs from HEAD: {name}" for name in sorted(paths & tracked & changed))
    if args.memory:
        errors.extend(local_errors(args.memory.resolve()))
    else:
        print("Local Claude memory not checked (optional --memory DIR)")
    if errors:
        raise SystemExit("\n".join(errors))
    print("OK")


if __name__ == "__main__":
    main()
