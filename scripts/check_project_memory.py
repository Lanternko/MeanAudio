"""Read-only link, handoff and optional local memory coverage checks."""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = (
    "AGENTS.md", "CLAUDE.md", "STRUCTURE.md", "docs/CURRENT.md",
    "docs/RESEARCH_INDEX.md", "docs/MODEL_NOTES.md", "docs/experiments/README.md",
)
LINK = re.compile(r"\]\(([^)\n]+)\)")
CODE_PATH = re.compile(r"`((?:docs|research|scripts)/[\w./-]+\.(?:md|json|py|sh))`")


def shared_files():
    paths = {ROOT / name for name in ENTRY}
    paths.update(ROOT / name for name in (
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
    parser.add_argument("--head", action="store_true", help="also compare shared files with Git HEAD")
    parser.add_argument("--memory", type=Path, help="optional local Claude project memory directory")
    args = parser.parse_args()
    paths = shared_files()
    errors = [f"missing: {name}" for name in sorted(paths) if not (ROOT / name).is_file()]
    print(f"Shared files checked: {len(paths)}")
    if args.head:
        def git(*cmd):
            return subprocess.check_output(["git", *cmd], cwd=ROOT).decode().splitlines()

        tracked = set(git("ls-tree", "-r", "--name-only", "HEAD"))
        changed = set(git("diff", "--name-only", "HEAD", "--", *sorted(paths)))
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
