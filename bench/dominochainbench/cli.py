"""Command line entry for DominoChainBench.

    dominochainbench check   [--tasks T]                       validate a task file
    dominochainbench judge   --videos DIR --out answers.jsonl ...  ask the VLM judge
    dominochainbench score   --answers ARM=answers.jsonl ... --out scores.json
    dominochainbench contact geom|vlm|score ...                contact quality (third axis)
    dominochainbench tamper  ...                               tamper test videos

``--tasks`` defaults to the 84 released tasks shipped with the package.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks.jsonl"
MODULES = {"judge": "judge", "score": "score", "contact": "contact_eval", "tamper": "tamper"}


def _with_tasks(argv: list[str]) -> list[str]:
    return argv if "--tasks" in argv else ["--tasks", str(TASKS), *argv]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    sys.path.insert(0, str(HERE))
    if cmd == "check":
        tasks = rest[rest.index("--tasks") + 1] if "--tasks" in rest else str(TASKS)
        sys.argv = ["gen_tasks.py", "--check", tasks]
        mod = "gen_tasks"
    elif cmd in MODULES:
        mod = MODULES[cmd]
        if cmd in ("judge", "score"):
            rest = _with_tasks(rest)
        elif cmd == "contact" and rest and rest[0] in ("geom", "vlm"):
            rest = [rest[0], *_with_tasks(rest[1:])]
        sys.argv = [f"{mod}.py", *rest]
    else:
        print(f"unknown command {cmd!r}\n{__doc__}", file=sys.stderr)
        return 2
    try:
        runpy.run_path(str(HERE / f"{mod}.py"), run_name="__main__")
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
