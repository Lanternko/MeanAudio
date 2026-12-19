"""Read-only link, handoff and optional local memory coverage checks."""

import argparse
import re
import subprocess
from pathlib import Path

if __package__:
    from .experiment_index import check_index
else:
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
    pages = re.findall(r"^const PageEnd: Page = .*?^\);", slides, re.M | re.S)
    if len(pages) != 1:
        errors.append("197: expected one PageEnd")
    else:
        lines = [line for line in pages[0].splitlines() if "錯音" in line]
        if len(lines) != 1 or not re.search(
            r"錯音只微降、不到平手帶</B>：MIDI 全部錯音，CE 只降\s*<Hi>0\.07</Hi>", lines[0]
        ):
            errors.append("197: PageEnd must report the small CE drop within the tie band")

    sections = re.split(r"^## ", current, flags=re.M)
    for key, heading, required, conflict in (
        ("197", "論文與簡報", ("combined 列，CE −0.073，微降且在平手帶內",), r"錯音全盲"),
        ("223", "223–225 跨主機證據", (
            "**223 終態 unknown，禁止據此重跑或接續。**",
            "先唯讀核對", "缺證據就維持 unknown", "不憑排隊日期、日誌或檔案存在重啟",
        ), r"(立即|直接|可以|允許|應該|自動)(重跑|重啟|恢復|接續)"),
        ("264", "264 的結論與限制", (
            "Part D 已有結果，CMI-RM 的 P1、P2 均未過",
            "僅改 head 不支持跨模型泛化。", "零樣本人類對齊上升屬探索結果",
        ), r"(?<!不)支持跨模型泛化|Part D (尚未|未跑)"),
    ):
        matches = [part for part in sections if part.startswith(heading + "\n")]
        if (len(matches) != 1 or any(item not in matches[0] for item in required)
                or re.search(conflict, matches[0])):
            errors.append(f"{key}: missing or contradictory handoff decision in {heading}")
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
