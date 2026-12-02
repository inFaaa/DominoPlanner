"""VLM-as-judge runner for DominoChainBench v4 (spec 3).

For each video: sample timestamped frames, ask every generated question in one
request per (phrasing, sample), validate the JSON, and write the raw answers.
The judge never sees the generation prompt, only neutral entity and event
descriptions and the questions.

Backends
  openai : any OpenAI-compatible chat endpoint (vLLM serving Qwen3.8-27B); frames as images
  codex  : GPT-5.6 through new_genharness CodexBackend (login node only); frames tiled
           into a few contact sheets
Modes (for the expectation-bias baselines in spec 5)
  video (default), no_video, first_frame, shuffled, reversed
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from questions import asked, generate  # noqa: E402

SYSTEM = (
    "You are a careful video analyst. You see frames sampled from one video, each stamped with its time in seconds. "
    "Answer every question only from what is visible in these frames. Do not assume what should happen physically; "
    "report what the video shows. If something cannot be seen clearly, answer cannot_tell. "
    "For every answer other than cannot_tell, cite one or more frame times as evidence."
)


def sample_frames(path: Path, fps: float, max_frames: int, width: int):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / src_fps if src_fps else 0
    times = [i / fps for i in range(int(dur * fps) + 1) if i / fps < dur]
    if len(times) > max_frames:
        step = len(times) / max_frames
        times = [times[int(i * step)] for i in range(max_frames)]
    want = {min(n - 1, int(round(t * src_fps))): t for t in times}
    frames, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            h, w = fr.shape[:2]
            fr = cv2.resize(fr, (width, int(h * width / w)))
            label = f"t={want[i]:.2f}s"
            cv2.rectangle(fr, (0, 0), (8 + 11 * len(label), 26), (0, 0, 0), -1)
            cv2.putText(fr, label, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append((want[i], fr))
        i += 1
    cap.release()
    return frames, dur


def encode(fr) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


def contact_sheets(frames, per_sheet=16, cols=4):
    import cv2
    import numpy as np
    sheets = []
    for s in range(0, len(frames), per_sheet):
        chunk = [f for _, f in frames[s:s + per_sheet]]
        h, w = chunk[0].shape[:2]
        rows = (len(chunk) + cols - 1) // cols
        canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        for k, fr in enumerate(chunk):
            r, c = divmod(k, cols)
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = fr
        sheets.append(canvas)
    return sheets


SPECIAL = ("cannot_tell", "not_present", "never")


def option_order(task, q, variant):
    """Options in a per-question, per-phrasing shuffled order, so the expected answer has no fixed position.
    Ordinal scales (counts, the 1-5 realism level) keep their natural order; 'cannot tell'-type options stay last."""
    opts = list(q["options"])
    if q["type"] == "count" or q["qid"] == "R_level":
        return opts
    body = [o for o in opts if o not in SPECIAL]
    random.Random(f"{task['task_id']}-{q['qid']}-{variant}").shuffle(body)
    return body + [o for o in opts if o in SPECIAL]


def build_prompt(task, qs, variant: int, duration: float, mode: str):
    lines = []
    if mode == "no_video":
        lines.append("You are not shown the video. Answer as well as you can from the descriptions alone.")
    lines.append(f"The video lasts {duration:.1f} seconds.")
    lines.append("Things that may appear in the video: " + "; ".join(e["name"] for e in task["entities"]) + ".")
    lines.append("")
    lines.append("Questions. Answer each with exactly one of its option ids.")
    for q in qs:
        opts = option_order(task, q, variant)
        text = q["text_a"] if variant == 0 else q["text_b"]
        if q["type"] == "time":
            lines.append(f"- id {q['qid']}: {text} Answer with the time in seconds read from the frame stamps "
                         "(for example 2.88), or never if it does not happen, or cannot_tell.")
        elif q["type"] == "choice":
            meaning = q["option_text"]
            lines.append(f"- id {q['qid']}: {text} Options: " + "; ".join(f"{o} = {meaning[o]}" for o in opts))
        else:
            lines.append(f"- id {q['qid']}: {text} Options: {', '.join(opts)}")
    lines.append("")
    lines.append('Return only JSON: {"answers": [{"id": "<question id>", "answer": "<option id>", "evidence": ["<t=..s>", ...]}, ...]} '
                 "with one entry per question, in any order.")
    return "\n".join(lines)


def parse_answers(text: str, qs):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None, "no json"
    try:
        data = json.loads(m.group(0))
    except Exception as e:
        return None, f"bad json: {e}"
    got = {}
    for a in data.get("answers", []):
        if isinstance(a, dict) and "id" in a:
            got[str(a["id"])] = a
    out, problems = {}, []
    for q in qs:
        a = got.get(q["qid"])
        if a is None:
            problems.append(f"missing {q['qid']}")
            continue
        ans = str(a.get("answer", "")).strip()
        if q["type"] == "time" and ans not in ("cannot_tell", "never"):
            try:
                ans = f"{float(ans.removeprefix('t=').removesuffix('s')):.2f}"
            except ValueError:
                problems.append(f"{q['qid']} bad time {ans}")
                continue
        elif ans not in q["options"]:
            problems.append(f"{q['qid']} bad option {ans}")
            continue
        ev = a.get("evidence") or []
        if ans not in ("cannot_tell", "never") and not ev:
            problems.append(f"{q['qid']} no evidence")
        out[q["qid"]] = {"answer": ans, "evidence": ev}
    return out, "; ".join(problems)


class OpenAIJudge:
    def __init__(self, base_url, model, temperature=0.7, timeout=900):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("JUDGE_API_KEY", "none"), timeout=timeout)
        self.model, self.temperature = model, temperature

    def ask(self, prompt, frames, n):
        content = [{"type": "text", "text": prompt}]
        for _, fr in frames:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode(fr)}"}})
        resp = self.client.chat.completions.create(
            model=self.model, n=n, temperature=self.temperature, max_tokens=12000,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        return [c.message.content for c in resp.choices]


class CodexJudge:
    def __init__(self, model="gpt-5.6-sol"):
        # needs the GenHarness repo (new_genharness/roles/codex_backend.py) and its internal gateway;
        # set DCB_GENHARNESS_ROOT when this file is not inside that repo
        parents = Path(__file__).resolve().parents
        root = Path(os.environ.get("DCB_GENHARNESS_ROOT") or (parents[5] if len(parents) > 5 else "."))
        if not (root / "new_genharness").exists():
            raise RuntimeError("the codex backend needs the GenHarness repo: set DCB_GENHARNESS_ROOT, "
                               "or use --backend openai with any OpenAI-compatible endpoint")
        sys.path.insert(0, str(root / "new_genharness"))
        os.environ.setdefault("NGH_CODEX_BACKEND", "gateway")
        # the login node's gateway proxy listens on localhost, not the codex_backend default
        os.environ.setdefault("NGH_CODEX_GATEWAY_PROXY", "http://localhost:10054/")
        from roles.codex_backend import CodexBackend
        self.backend = CodexBackend(model=model, timeout=1800)

    def ask(self, prompt, frames, n):
        import cv2
        outs = []
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for k, sh in enumerate(contact_sheets(frames) if frames else []):
                p = Path(td) / f"sheet{k}.jpg"
                cv2.imwrite(str(p), sh, [cv2.IMWRITE_JPEG_QUALITY, 85])
                paths.append(p)
            for _ in range(n):
                r = self.backend.run(SYSTEM + "\n\nThe attached images are contact sheets of frames in time order, "
                                     "left to right, top to bottom.\n\n" + prompt, images=paths)
                outs.append(r.text)
        return outs


def judge_video(judge, task, video, args):
    qs = asked(generate(task))
    if getattr(args, "checks", None):
        qs = [q for q in qs if q["check"] in args.checks or q["check"][:1] in args.checks]
    still_qs = [q for q in qs if q.get("view") == "still"]
    qs = [q for q in qs if q.get("view") != "still"]
    frames, dur = sample_frames(video, args.fps, args.max_frames, args.width)
    if args.mode == "no_video":
        frames = []
    elif args.mode == "first_frame":
        frames = frames[:1]
    elif args.mode == "shuffled":
        random.Random(video.name).shuffle(frames)
        frames = [(i / args.fps, f) for i, (_, f) in enumerate(frames)]
    elif args.mode == "reversed":
        frames = frames[::-1]
    records = []
    for variant in range(args.variants):
        prompt = build_prompt(task, qs, variant, dur, args.mode)
        texts = None
        for attempt in range(3):
            try:
                texts = judge.ask(prompt, frames, args.samples)
                break
            except Exception as e:
                print(f"  ask failed ({attempt + 1}/3): {type(e).__name__}: {str(e)[:200]}", flush=True)
                time.sleep(10 * (attempt + 1))
        for s, text in enumerate(texts or []):
            ans, problems = parse_answers(text, qs)
            # judges sometimes drop a question from a long list; ask once more for just those
            missing = [q for q in qs if q["qid"] not in (ans or {})]
            if ans is not None and missing:
                try:
                    retry = judge.ask(build_prompt(task, missing, variant, dur, args.mode), frames, 1)[0]
                    extra, _ = parse_answers(retry, missing)
                    ans.update(extra or {})
                    still = [q["qid"] for q in missing if q["qid"] not in ans]
                    problems = (f"re-asked {len(missing)}; still missing {still}" if still
                                else f"re-asked {len(missing)}; recovered")
                except Exception as e:
                    problems += f"; re-ask failed: {type(e).__name__}"
            records.append({"video": video.name, "task_id": task["task_id"], "judge": args.judge_name, "mode": args.mode,
                            "rv": 4, "variant": variant, "sample": s, "n_frames": len(frames), "answers": ans or {},
                            "problems": problems, "raw": None if ans else (text or "")[:4000]})
    # appearance questions: one request per still (20/50/80% of the clip), so motion cannot sway them
    if still_qs and args.mode == "video":
        stills = [frames[int(len(frames) * f)] for f in (0.2, 0.5, 0.8)] if frames else []
        for variant in range(args.variants):
            prompt = build_prompt(task, still_qs, variant, dur, args.mode).replace(
                f"The video lasts {dur:.1f} seconds.", "You are shown one still image.")
            for k, st in enumerate(stills):
                try:
                    text = judge.ask(prompt, [st], 1)[0]
                except Exception as e:
                    print(f"  still ask failed: {type(e).__name__}", flush=True)
                    continue
                ans, problems = parse_answers(text, still_qs)
                records.append({"video": video.name, "task_id": task["task_id"], "judge": args.judge_name,
                                "mode": args.mode, "rv": 4, "variant": variant, "sample": 100 + k, "n_frames": 1,
                                "answers": ans or {}, "problems": problems, "raw": None if ans else (text or "")[:2000]})
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--videos", type=Path, required=True, help="directory of <task_id>__<seed>.mp4 (or <task_id>.mp4)")
    ap.add_argument("--out", type=Path, required=True, help="answers JSONL (appended)")
    ap.add_argument("--backend", choices=("openai", "codex"), required=True)
    ap.add_argument("--judge-name", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:30021/v1")
    ap.add_argument("--model", default="Qwen3.8-27B")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--mode", default="video", choices=("video", "no_video", "first_frame", "shuffled", "reversed"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--glob", default="*.mp4")
    ap.add_argument("--checks", nargs="*", default=None, help="ask only questions of these checks (e.g. R)")
    ap.add_argument("--repair", action="store_true",
                    help="re-ask only the missing questions of existing records in --out, then rewrite it")
    args = ap.parse_args()

    tasks = {t["task_id"]: t for t in (json.loads(l) for l in args.tasks.read_text().splitlines() if l.strip())}
    if args.repair:
        return repair(args, tasks)
    videos = sorted(args.videos.glob(args.glob))
    done = set()
    if args.out.exists():
        for l in args.out.read_text().splitlines():
            r = json.loads(l)
            done.add((r["video"], r["judge"], r["mode"]))
    todo = [v for v in videos if v.stem.split("__")[0] in tasks and (v.name, args.judge_name, args.mode) not in done]
    print(f"videos={len(videos)} todo={len(todo)} judge={args.judge_name} mode={args.mode}", flush=True)
    judge = OpenAIJudge(args.base_url, args.model) if args.backend == "openai" else CodexJudge()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def run(v):
        t0 = time.time()
        try:
            recs = judge_video(judge, tasks[v.stem.split("__")[0]], v, args)
        except Exception as e:  # one bad or vanished video must not stop the batch
            print(f"SKIP {v.name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return
        with open(args.out, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        bad = sum(1 for r in recs if r["problems"])
        print(f"DONE {v.name} records={len(recs)} with_problems={bad} {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(run, todo))


def repair(args, tasks):
    judge = OpenAIJudge(args.base_url, args.model) if args.backend == "openai" else CodexJudge()
    recs = [json.loads(l) for l in args.out.read_text().splitlines() if l.strip()]
    frames_cache = {}

    def fix(r):
        if r["judge"] != args.judge_name or r["mode"] != "video":
            return
        task = tasks[r["task_id"]]
        qmap = {q["qid"]: q for q in asked(generate(task))}
        still_rec = r.get("sample", 0) >= 100
        # re-ask only what this record was asked: the same view (one still vs. the whole clip) and the
        # same check families it already answered
        families = {qmap[k]["check"] for k in r["answers"] if k in qmap}
        missing = [q for q in qmap.values() if q["qid"] not in r["answers"] and q["check"] in families
                   and (q.get("view") == "still") == still_rec]
        if not missing:
            return
        video = args.videos / r["video"]
        if r["video"] not in frames_cache:
            frames_cache[r["video"]] = sample_frames(video, args.fps, args.max_frames, args.width)
        frames, dur = frames_cache[r["video"]]
        prompt = build_prompt(task, missing, r["variant"], dur, "video")
        if still_rec:
            frames = [frames[int(len(frames) * (0.2, 0.5, 0.8)[r["sample"] - 100])]]
            prompt = prompt.replace(f"The video lasts {dur:.1f} seconds.", "You are shown one still image.")
        try:
            text = judge.ask(prompt, frames, 1)[0]
        except Exception as e:
            print(f"  repair failed {r['video']}: {type(e).__name__}", flush=True)
            return
        extra, _ = parse_answers(text, missing)
        r["answers"].update(extra or {})
        still = [q["qid"] for q in missing if q["qid"] not in r["answers"]]
        r["problems"] = f"repaired {len(missing)}; still missing {still}" if still else f"repaired {len(missing)}; recovered"
        print(f"REPAIRED {r['video']} v{r['variant']} s{r['sample']}: {r['problems']}", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(fix, recs))
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in recs))
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
