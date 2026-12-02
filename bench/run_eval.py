#!/usr/bin/env python3
"""Evaluate a directory of videos on DominoChainBench in one command.

Videos are named <task_id>.mp4 or <task_id>__<seed>.mp4. The judge is any
OpenAI compatible multimodal endpoint (Qwen3.8-27B served by vLLM in the paper).
Running two judges and scoring with both follows the paper protocol, where a
verdict counts only when both judges agree.

    python bench/run_eval.py --videos my_videos/ --out results/ \
        --judge-url http://127.0.0.1:8000/v1 --judge-model Qwen3.8-27B
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dominochainbench.cli import main as cli  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="model", help="row name in scores.json")
    ap.add_argument("--judge-url", action="append", required=True,
                    help="OpenAI compatible endpoint; repeat for a second judge")
    ap.add_argument("--judge-model", action="append", default=None,
                    help="model name per --judge-url (default Qwen3.8-27B)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    models = a.judge_model or ["Qwen3.8-27B"] * len(a.judge_url)
    answers = []
    for i, (url, model) in enumerate(zip(a.judge_url, models)):
        name = f"judge{i}_{model.replace('/', '_')}"
        out = a.out / f"answers.{name}.jsonl"
        rc = cli(["judge", "--videos", str(a.videos), "--out", str(out), "--backend", "openai",
                  "--base-url", url, "--model", model, "--judge-name", name, "--workers", str(a.workers)])
        if rc:
            return rc
        answers.append(f"{a.name}={out}")
    return cli(["score", "--answers", *answers, "--out", str(a.out / "scores.json")])


if __name__ == "__main__":
    sys.exit(main())
