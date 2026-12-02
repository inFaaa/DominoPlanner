"""Patch the release tasks (pairs of normal + twin) to the stricter task format, with GPT-5.6.

1. complete the graph: every object the body mentions that takes part in an interaction is an entity, and
   every interaction (touch, push, release, fill) is its own event and edge (e.g. "the marble strikes the plug,
   water flows" becomes marble rolls -> plug knocked out (contact) -> water flows (support_removal));
2. twins get a reach (the arrival at the blocker) and their forbidden events are gated by it; bystander
   forbidden events in normal tasks are gated by the event that would disturb them;
3. every merge input gets an arrival description, so its arrival time can be read.
The body stays as it is unless the text itself lacks an object the graph needs; such pairs are flagged
(their videos must be regenerated). Every patched pair must pass gen_tasks.check.

  python patch_tasks.py --tasks tasks.jsonl --out tasks_v2.jsonl
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_tasks import FORMAT, check, finish  # noqa: E402
from schema import EVENT_CLASSES, FORK_RULES, HANDOFFS, MATERIALS, MERGE_RULES, PHYSICS, VALIDITY  # noqa: E402

_parents = Path(__file__).resolve().parents
if len(_parents) > 5 and (_parents[5] / "new_genharness").exists():
    sys.path.insert(0, str(_parents[5] / "new_genharness"))
os.environ.setdefault("NGH_CODEX_BACKEND", "gateway")
os.environ.setdefault("NGH_CODEX_GATEWAY_PROXY", "http://localhost:10054/")

ASK = """You are revising a pair of DominoChainBench tasks (a normal task and its near-miss twin) to a stricter format.

{fmt}

Revise both tasks:
1. Complete the graph. Every object the body mentions that takes part in an interaction must be an entity, and every
   physical interaction in the body (one object touches, pushes, releases, opens, fills or reaches another) must be its
   own event and edge. Example: "a marble rolls down and strikes the plug in a water tube; blue water flows out" needs
   the plug as an entity and the chain marble rolls -> plug is knocked out (contact) -> water flows (support_removal).
   Keep existing event ids when the meaning is unchanged; give new events new ids; update forks, merges, lifecycle,
   concurrent and final to match. Do not invent interactions the body does not describe.
2. Twin: add reach = the arrival at the blocker (from = the event that brings the moving object there, subject = the
   blocker entity, desc = what happens, e.g. "the glass marble strikes the chalk, which stays upright"). The twin's
   events and edges are the normal task's events and edges before the block, with the same ids. Every twin forbidden
   event is gated_by its reach.
3. Normal task: every forbidden (bystander) event is gated_by the event that would disturb it.
4. Every merge gets arrive: one description per input of the moment that input arrives or is ready.
5. Keep the body text unchanged unless the body itself lacks an object or interaction the graph needs; if you must
   change it, change as little as possible and set body_changed to true with the reason.

Current tasks:
NORMAL: {normal}
TWIN: {twin}
{errors}
Return JSON: {{"normal": {{...full task...}}, "twin": {{...full task...}}, "body_changed": false, "reason": "", "notes": "what you changed"}}"""


def strip(t):
    return {k: v for k, v in t.items() if k != "prompt"}


def patch_pair(normal, twin, backend, attempts=4):
    fmt = FORMAT.format(materials=sorted(MATERIALS), physics=sorted(PHYSICS), classes=sorted(EVENT_CLASSES),
                        handoffs=sorted(HANDOFFS), forks=sorted(FORK_RULES), merges=sorted(MERGE_RULES), validity=sorted(VALIDITY))
    errors = ""
    for attempt in range(attempts):
        r = backend.run(ASK.format(fmt=fmt, normal=json.dumps(strip(normal), ensure_ascii=False),
                                   twin=json.dumps(strip(twin), ensure_ascii=False), errors=errors))
        text = r.text or ""
        try:
            data = json.loads(text[text.index("{"):text.rindex("}") + 1])
            n, w = data["normal"], data["twin"]
        except Exception as e:
            errors = f"\nYour previous answer was not valid JSON ({type(e).__name__}); return only the JSON object.\n"
            continue
        for t, src in ((n, normal), (w, twin)):
            for k in ("task_id", "structure", "difficulty", "view", "duration_s", "variant", "twin"):
                t[k] = src[k]  # identity fields never change
        bad = check([n, w])
        if not bad:
            n, w = finish(n), finish(w)
            meta = {"body_changed": bool(data.get("body_changed")) or n["body"] != normal["body"] or w["body"] != twin["body"],
                    "reason": data.get("reason", ""), "notes": data.get("notes", "")}
            return n, w, meta
        errors = ("\nYour previous answer had these problems; fix them and return both tasks again:\n"
                  + "\n".join(f"- {k}: {'; '.join(v)}" for k, v in bad.items()) + "\n")
    raise RuntimeError(f"{normal['task_id']}: still failing\n{errors}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from roles.codex_backend import CodexBackend
    backend = CodexBackend(model="gpt-5.6-sol", timeout=1800)
    tasks = [json.loads(l) for l in a.tasks.read_text().splitlines() if l.strip()]
    by_id = {t["task_id"]: t for t in tasks}
    pairs = [(t, by_id[t["twin"]]) for t in tasks if t["variant"] == "normal"]
    done = {}
    if a.out.exists():
        for l in a.out.read_text().splitlines():
            t = json.loads(l)
            done[t["task_id"]] = t
    todo = [p for p in pairs if p[0]["task_id"] not in done]
    log = a.out.with_suffix(".log.jsonl")

    def run(p):
        try:
            n, w, meta = patch_pair(p[0], p[1], backend)
        except Exception as e:
            print(f"FAILED {p[0]['task_id']}: {str(e)[:300]}", flush=True)
            return None
        with open(a.out, "a") as f:
            f.write(json.dumps(n, ensure_ascii=False) + "\n" + json.dumps(w, ensure_ascii=False) + "\n")
        with open(log, "a") as f:
            f.write(json.dumps({"pair": n["task_id"], **meta}, ensure_ascii=False) + "\n")
        print(f"PATCHED {n['task_id']} events {len(p[0]['events'])}->{len(n['events'])} body_changed={meta['body_changed']} "
              f"| {meta['notes'][:160]}", flush=True)
        return n["task_id"]

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, todo))
    final = [json.loads(l) for l in a.out.read_text().splitlines() if l.strip()]
    print(f"patched {len(final)}/{len(tasks)} tasks; check:", check(final) or "all pass")


if __name__ == "__main__":
    main()
