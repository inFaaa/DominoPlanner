"""Author the release task set with GPT-5.6 and check every task (spec 2, 6.1).

For each of the 7 structures GPT-5.6 writes 6 tasks (difficulty about 40% easy,
35% medium, 25% hard) and one near-miss twin per task, in the same JSON format as
pilot_tasks.py, with the pilot tasks as examples. Every task then goes through the
deterministic checks below; a structure whose tasks fail is sent back with the
errors (up to 3 attempts). Runs on the login node (gateway).

  python gen_tasks.py --out tasks_release.jsonl            # author + check
  python gen_tasks.py --check tasks_release.jsonl          # check only
"""
import argparse
import collections
import difflib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import (EVENT_CLASSES, FORK_RULES, HANDOFFS, MATERIALS, MERGE_RULES, PHYSICS,  # noqa: E402
                    STRUCTURES, VALIDITY, VIEW_TEXT)
import pilot_tasks  # noqa: E402

# the GPT-5.6 author backend lives in the GenHarness repo; checking tasks does not need it
_parents = Path(__file__).resolve().parents
if len(_parents) > 5 and (_parents[5] / "new_genharness").exists():
    sys.path.insert(0, str(_parents[5] / "new_genharness"))
os.environ.setdefault("NGH_CODEX_BACKEND", "gateway")
os.environ.setdefault("NGH_CODEX_GATEWAY_PROXY", "http://localhost:10054/")

ABBR = {"single_collision": "sc", "serial_chain": "se", "fork": "fk", "merge": "mg",
        "pause_wait": "pw", "cross_material": "cm", "combination": "cb"}
PHYS_MATERIAL = {"granular_flow": "granular", "liquid_flow": "liquid", "gas_fill": "gas"}

GUIDE = {
    "single_collision": "one moving object hits one other object; easy = 2 objects, harder = add bystanders that must not move, or a precise stop",
    "serial_chain": "a linear chain of 3 to 6 stages, each stage triggered by contact or support removal from the previous one",
    "fork": "one event that starts several branches at once (AND), exactly one of several (XOR), or a split of a resource (partition)",
    "merge": "several inputs that must all arrive (AND), any one (OR) or k of n (k_of_n) before a node fires; say in text what happens to arrived inputs",
    "pause_wait": "a process that is stopped partway (pause) and resumes only after a condition, or one branch that waits holding its result",
    "cross_material": "a chain that passes through at least two materials among rigid, granular (sand), liquid (water) and gas (smoke)",
    "combination": "combine at least two of: fork, merge, pause/wait, cross-material, in one setup",
}

FORMAT = """Each task is a JSON object with these fields (see the examples):
- task_id (string, given below), structure, difficulty ("easy" | "medium" | "hard"), view: "side", duration_s: 5 or 10
- body: the prompt for the video model, plain present tense, describing the setup and what happens. Do NOT add camera text.
- entities: [{{id, name, material}}], name is a noun phrase with "the" (e.g. "the red ball"); material in {materials}
- events: [{{id, subject, desc, physics, material, class, start, branch?}}]
    subject = exactly one entity name; desc = short neutral sentence of what happens ("the red ball rolls down the ramp")
    physics in {physics}; class in {classes}; start = "initial" (already moving or set off at the start) or "triggered"
    single_topple = one object tipping over; rigid_topple = a row of dominoes; granular_flow needs a granular entity, liquid_flow a liquid one, gas_fill a gas one
- edges: [{{from, to, handoff}}], handoff in {handoffs}; every triggered event needs at least one incoming edge; no cycles
- forks: [{{at, rule, branches, resource}}] rule in {forks}, resource "broadcast" | "split"
- merges: [{{node, rule, k?, inputs, validity, visible, arrive}}] rule in {merges}, validity in {validity}; visible = a visible
    state sentence; arrive = {{input event id: "the moment that input arrives or is ready", e.g. "the first weight lands on the pan"}}
- lifecycle: [{{kind: "pause", process, resume, resume_on, held}}] (resume event has class "resume") or [{{kind: "wait", process, resume, resume_on, held}}]
- concurrent: [[event ids that move at the same time]]
- forbidden: [{{id: "f1", subject, desc, gated_by}}] things that must not happen (bystanders; twins list the blocked downstream
    events here); gated_by = the event or reach that must happen for the check to mean anything (a bystander next to the
    falling block is gated by the fall; a twin's blocked events are gated by its reach)
- reach (twins): [{{id: "r1", from, subject, desc}}] the arrival at the blocker that must happen, e.g. from = the ball's event,
    subject = "the dam gate", desc = "the wooden ball hits the bolted dam gate, which stays shut"
- final: {{desc, event}} the end state and the last event
- twin: the task_id of its partner; variant: "normal" or "twin"
A twin keeps the same scene and objects but changes exactly ONE stated condition (e.g. "but the gate is bolted shut") so the
chain stops at that point: its events and edges are the part before the block, the blocked events go to forbidden, and final
describes the blocked end state. The twin body copies the normal body word for word up to the blocked step, states the
changed condition there, and then only says the remaining objects stay still."""

ASK = """You are writing tasks for DominoChainBench, a benchmark of multi-stage physical causality in generated videos.
Structure: {structure} - {guide}

{fmt}

Write 6 normal tasks and their 6 twins (12 objects) for this structure. Difficulty: {diff}. Task ids: {ids}.
Make the 6 setups clearly different from each other and from the examples (different objects, materials, mechanisms, rooms);
everything must be physically plausible, buildable on a table, and visible from a fixed side camera. Easy tasks have 2-3
events, medium 3-5, hard 5-8. Use duration_s 5 only for easy tasks with at most 2 events, otherwise 10.

Examples (pilot tasks):
{examples}
{errors}
Return JSON: {{"tasks": [ ...12 task objects... ]}}"""


def check(tasks):
    """Deterministic task-spec checks (spec 6.1). Returns {task_id: [errors]}."""
    errs = collections.defaultdict(list)
    ids = collections.Counter(t.get("task_id") for t in tasks)
    by_id = {t.get("task_id"): t for t in tasks}
    for t in tasks:
        tid = t.get("task_id")
        E = errs[tid]
        if ids[tid] > 1:
            E.append("duplicate task_id")
        for f in ("structure", "view", "duration_s", "entities", "events", "edges", "final", "variant", "body"):
            if f not in t:
                E.append(f"missing field {f}")
        if E:
            continue
        if t["structure"] not in STRUCTURES:
            E.append(f"bad structure {t['structure']}")
        if t["view"] != "side":
            E.append("view must be side")
        if t["duration_s"] not in (5, 10):
            E.append("duration_s must be 5 or 10")
        if t.get("difficulty") not in ("easy", "medium", "hard"):
            E.append("difficulty must be easy/medium/hard")
        ent = {e["name"]: e for e in t["entities"]}
        if len({e["id"] for e in t["entities"]}) != len(t["entities"]):
            E.append("duplicate entity id")
        for e in t["entities"]:
            if e.get("material") not in MATERIALS:
                E.append(f"entity {e.get('id')} bad material {e.get('material')}")
        ev = {e["id"]: e for e in t["events"]}
        if len(ev) != len(t["events"]):
            E.append("duplicate event id")
        if not ev:
            E.append("no events")
        for e in t["events"]:
            if e.get("subject") not in ent:
                E.append(f"event {e['id']} subject '{e.get('subject')}' is not an entity name")
            if e.get("physics") not in PHYSICS:
                E.append(f"event {e['id']} bad physics {e.get('physics')}")
            elif e["physics"] in PHYS_MATERIAL and ent.get(e.get("subject"), {}).get("material") != PHYS_MATERIAL[e["physics"]]:
                E.append(f"event {e['id']} physics {e['physics']} needs a {PHYS_MATERIAL[e['physics']]} subject")
            if e.get("class") not in EVENT_CLASSES:
                E.append(f"event {e['id']} bad class {e.get('class')}")
            if e.get("start") not in ("initial", "triggered"):
                E.append(f"event {e['id']} start must be initial/triggered")
        parents = collections.defaultdict(list)
        for ed in t["edges"]:
            if ed.get("from") not in ev or ed.get("to") not in ev:
                E.append(f"edge {ed} references unknown event")
                continue
            if ed.get("handoff") not in HANDOFFS:
                E.append(f"edge {ed['from']}->{ed['to']} bad handoff {ed.get('handoff')}")
            parents[ed["to"]].append(ed["from"])
        for e in t["events"]:
            if e.get("start") == "triggered" and not parents[e["id"]]:
                E.append(f"triggered event {e['id']} has no incoming edge")
        # acyclic
        indeg = collections.Counter(ed["to"] for ed in t["edges"] if ed.get("to") in ev)
        ready = [e for e in ev if indeg[e] == 0]
        seen = 0
        while ready:
            x = ready.pop()
            seen += 1
            for ed in t["edges"]:
                if ed.get("from") == x and ed.get("to") in ev:
                    indeg[ed["to"]] -= 1
                    if indeg[ed["to"]] == 0:
                        ready.append(ed["to"])
        if seen != len(ev):
            E.append("event graph has a cycle")
        for fk in t.get("forks", []):
            if fk.get("rule") not in FORK_RULES or fk.get("resource") not in ("broadcast", "split"):
                E.append(f"fork at {fk.get('at')} needs rule in {sorted(FORK_RULES)} and resource broadcast/split")
            for b in fk.get("branches", []):
                if fk.get("at") not in parents.get(b, []):
                    E.append(f"fork branch {b} has no edge from {fk.get('at')}")
        for mg in t.get("merges", []):
            if mg.get("rule") not in MERGE_RULES or mg.get("validity") not in VALIDITY or not mg.get("visible"):
                E.append(f"merge at {mg.get('node')} needs rule, validity and visible")
            if mg.get("rule") == "k_of_n" and not isinstance(mg.get("k"), int):
                E.append(f"merge at {mg.get('node')} k_of_n needs integer k")
            for i in mg.get("inputs", []):
                if i not in parents.get(mg.get("node"), []):
                    E.append(f"merge input {i} has no edge into {mg.get('node')}")
        for lc in t.get("lifecycle", []):
            for f in ("kind", "process", "resume", "resume_on", "held"):
                if not lc.get(f):
                    E.append(f"lifecycle missing {f}")
            if lc.get("kind") == "pause":
                if ev.get(lc.get("resume"), {}).get("class") != "resume":
                    E.append("pause: resume event must have class resume")
                if lc.get("resume_on") not in parents.get(lc.get("resume"), []):
                    E.append("pause: resume event needs an edge from resume_on")
        for grp in t.get("concurrent", []):
            for i in grp:
                if i not in ev:
                    E.append(f"concurrent group references unknown event {i}")
        reach_ids = set()
        for r in t.get("reach", []):
            if not str(r.get("id", "")).startswith("r") or r.get("id") in ev:
                E.append(f"reach id {r.get('id')} must start with r and differ from event ids")
            if r.get("from") not in ev:
                E.append(f"reach {r.get('id')} from unknown event {r.get('from')}")
            if r.get("subject") not in ent:
                E.append(f"reach {r.get('id')} subject '{r.get('subject')}' is not an entity name")
            if not r.get("desc"):
                E.append(f"reach {r.get('id')} needs desc")
            reach_ids.add(r.get("id"))
        for f in t.get("forbidden", []):
            g = f.get("gated_by")
            if g not in ev and g not in reach_ids:
                E.append(f"forbidden {f.get('id')} needs gated_by = the event or reach that must happen for it to be tested")
            if t["variant"] == "twin" and g not in reach_ids:
                E.append(f"twin forbidden {f.get('id')} must be gated by a reach (the arrival at the blocker)")
        for mg in t.get("merges", []):
            arr = mg.get("arrive") or {}
            for i in mg.get("inputs", []):
                if not arr.get(i):
                    E.append(f"merge at {mg.get('node')}: arrive needs a description for input {i}")
        if t["variant"] == "twin" and not t.get("reach"):
            E.append("twin needs reach: the moment the chain arrives at the blocker")
        fin = t["final"]
        if not fin.get("desc") or fin.get("event") not in ev:
            E.append("final needs desc and an existing event")
        if t["variant"] == "twin":
            if not t.get("forbidden"):
                E.append("twin needs forbidden (blocked) events")
            partner = by_id.get(t.get("twin"))
            if not partner:
                E.append(f"twin partner {t.get('twin')} missing")
            else:
                # same scene: identical objects, and the text shares most of the setup (the part after
                # the block necessarily differs, more so for long chains and forks)
                if {e["name"] for e in t["entities"]} != {e["name"] for e in partner["entities"]}:
                    E.append("twin must have exactly the same entities as its partner")
                sim = difflib.SequenceMatcher(None, partner["body"], t["body"]).ratio()
                if sim < 0.45:
                    E.append(f"twin body differs too much from its partner (similarity {sim:.2f}); copy the partner body "
                             f"word for word up to the blocked step")
                if not {(e["from"], e["to"]) for e in t["edges"]} <= {(e["from"], e["to"]) for e in partner["edges"]}:
                    E.append("twin edges must be a subset of the partner's")
        elif t["variant"] != "normal":
            E.append("variant must be normal or twin")
    return {k: v for k, v in errs.items() if v}


def finish(t):
    """Fill the fields the question generator expects."""
    t = dict(t)
    t["prompt"] = t["body"].strip() + " " + VIEW_TEXT[t["view"]]
    for k in ("forks", "merges", "lifecycle", "concurrent", "forbidden"):
        t.setdefault(k, [])
    t.setdefault("twin", None)
    return t


def author(structure, backend, attempts=5):
    a = ABBR[structure]
    ids = [f"{a}{k:02d}" for k in range(1, 7)]
    all_ids = ", ".join(f"{i} (normal) / {i}t (twin)" for i in ids)
    # 17 easy / 15 medium / 10 hard over the 42 normal tasks (about 40 / 35 / 25 %)
    diff = {"single_collision": "3 easy, 2 medium, 1 hard", "serial_chain": "3 easy, 2 medium, 1 hard",
            "fork": "3 easy, 2 medium, 1 hard", "merge": "2 easy, 2 medium, 2 hard",
            "pause_wait": "2 easy, 3 medium, 1 hard", "cross_material": "2 easy, 2 medium, 2 hard",
            "combination": "2 easy, 2 medium, 2 hard"}[structure]
    examples = "\n".join(json.dumps({k: v for k, v in t.items() if k != "prompt"} | {"body": t["prompt"].replace(" " + VIEW_TEXT["side"], "")},
                                    ensure_ascii=False) for t in pilot_tasks.TASKS)
    fmt = FORMAT.format(materials=sorted(MATERIALS), physics=sorted(PHYSICS), classes=sorted(EVENT_CLASSES),
                        handoffs=sorted(HANDOFFS), forks=sorted(FORK_RULES), merges=sorted(MERGE_RULES), validity=sorted(VALIDITY))
    errors = ""
    for attempt in range(attempts):
        r = backend.run(ASK.format(structure=structure, guide=GUIDE[structure], fmt=fmt, diff=diff, ids=all_ids,
                                   examples=examples, errors=errors))
        text = r.text or ""
        try:
            data = json.loads(text[text.index("{"):text.rindex("}") + 1])
            tasks = data["tasks"]
        except Exception as e:
            errors = f"\nYour previous answer was not valid JSON ({type(e).__name__}). Return only the JSON object.\n"
            continue
        for t in tasks:
            t["structure"] = structure
            # the id says which is which; fix mislabelled variant/twin fields instead of re-asking
            tid = str(t.get("task_id", ""))
            if tid.endswith("t"):
                t["variant"], t["twin"] = "twin", tid[:-1]
            else:
                t["variant"], t["twin"] = "normal", tid + "t"
        bad = check(tasks)
        print(f"{structure} attempt {attempt + 1}: {len(tasks)} tasks, {len(bad)} with errors", flush=True)
        if not bad and len(tasks) == 12:
            return [finish(t) for t in tasks]
        errors = ("\nYour previous answer had these problems; fix them and return all 12 tasks again:\n"
                  + "\n".join(f"- {k}: {'; '.join(v)}" for k, v in bad.items())
                  + ("" if len(tasks) == 12 else f"\n- expected 12 tasks, got {len(tasks)}") + "\n")
    raise RuntimeError(f"{structure}: tasks still failing after {attempts} attempts:\n{errors}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", type=Path)
    ap.add_argument("--structures", nargs="*", default=STRUCTURES)
    a = ap.parse_args()
    if a.check:
        tasks = [json.loads(l) for l in a.check.read_text().splitlines() if l.strip()]
        bad = check(tasks)
        print(f"{len(tasks)} tasks, {len(bad)} with errors")
        for k, v in bad.items():
            print(k, v)
        return
    from concurrent.futures import ThreadPoolExecutor
    from roles.codex_backend import CodexBackend
    backend = CodexBackend(model="gpt-5.6-sol", timeout=1800)
    done = {}
    if a.out.exists():
        for l in a.out.read_text().splitlines():
            t = json.loads(l)
            done.setdefault(t["structure"], []).append(t)
    todo = [s for s in a.structures if s not in done]
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(author, s, backend): s for s in todo}
        for fu in as_completed(futs):
            s = futs[fu]
            try:
                tasks = fu.result()
            except Exception as e:  # one structure failing must not lose the others
                print(f"{s} FAILED: {str(e)[:500]}", flush=True)
                continue
            done[s] = tasks
            with open(a.out, "a") as f:
                for t in tasks:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
            print(f"{s} written", flush=True)
    allt = [t for s in STRUCTURES for t in done.get(s, [])]
    print(f"total {len(allt)} tasks;", dict(collections.Counter((t["structure"], t["difficulty"]) for t in allt if t["variant"] == "normal")))


if __name__ == "__main__":
    main()
