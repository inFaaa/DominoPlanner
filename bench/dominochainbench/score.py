"""Turn judge answers into verdicts for DominoChainBench v4 (spec 4, 7).

Per judge, samples from both phrasings are pooled: a choice needs a strict
majority, a time is the median and the two phrasings' medians must agree
within 0.5 s. Order, delay, concurrency and resume checks are computed from
the times. Judges are then combined: a verdict counts only when both judges
give the same definite verdict, otherwise it is unscoreable, and unscoreable
never counts as a pass. A question whose required events did not occur is
not applicable.

Main score: causal chain score. Each edge A->B is verified when A and B
occur, A starts before B, B's cause is named as A, the handoff delay is in
its window and (for contact) A is touching B when B starts. Forbidden events
count as one unit each (verified when they do not occur). Scene checks
(A1-A3) are reported separately and do not enter the main score.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from questions import generate  # noqa: E402

PASS, FAIL, UNS, NA = "pass", "fail", "unscoreable", "n/a"
LAYER_NAMES = {1: "overall_causality", 2: "event_physics", 3: "handoff", 4: "control_flow", 5: "scene"}
EDGE_PARTS = ("C2", "C3", "H3", "H2")


def num(a):
    try:
        return float(a)
    except (TypeError, ValueError):
        return None


def resolve_choice(answers):
    c = collections.Counter(answers)
    top, n = c.most_common(1)[0]
    return top if n * 2 > len(answers) else "unstable"


def resolve_time(per_variant):
    flat = [a for pv in per_variant for a in pv]
    for special in ("never", "cannot_tell"):
        if sum(a == special for a in flat) * 2 > len(flat):
            return special
    meds = []
    for pv in per_variant:
        nums = sorted(x for x in map(num, pv) if x is not None)
        if not nums:
            return "unstable"
        meds.append(nums[len(nums) // 2])
    if max(meds) - min(meds) > 0.5:
        return "unstable"
    return f"{sum(meds) / len(meds):.2f}"


def resolve_judge(records, qs):
    variants = sorted({r["variant"] for r in records})
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in records:
        for q in qs:
            if q["check"] in ("RA", "RD", "RM") and r.get("rv", 0) < 3:
                continue  # realism answers from before the still/video split use other option ids
            a = r["answers"].get(q["qid"])
            if a is not None:
                by[q["qid"]][r["variant"]].append(a["answer"])
    out = {}
    for q in qs:
        if q.get("derived"):
            continue
        pv = [by[q["qid"]][v] for v in variants]
        if q["check"] in ("RA", "RD", "RM"):
            pv = [x for x in pv if x] or pv  # realism comes from its own records
        if any(not x for x in pv):
            out[q["qid"]] = "missing"
        elif q["type"] == "time":
            out[q["qid"]] = resolve_time(pv)
        else:
            out[q["qid"]] = resolve_choice([a for x in pv for a in x])
    return out


def rule_verdict(q, ans):
    rule = q["rule"]
    t = rule["type"]
    if t == "order":
        a, b = ans.get(rule["a"]), ans.get(rule["b"])
        if "never" in (a, b):
            return NA
        a, b = num(a), num(b)
        return UNS if None in (a, b) else (PASS if b >= a - rule["tol"] else FAIL)
    if t == "timing":
        ref, mv = ans.get(rule["ref"]), ans.get(rule["qid"])
        if mv == "never":
            return NA
        if ref == "never":
            return FAIL  # B started although A never reached it
        ref, mv = num(ref), num(mv)
        if None in (ref, mv):
            return UNS
        lo, hi = rule["window"]
        return PASS if lo <= mv - ref <= hi else FAIL
    if t == "resume":
        # a pause must be measured: a stop time before the release condition, held for at least
        # 0.5 s, and the motion resumes only once the condition has happened
        stop, on, res = ans.get(rule["stop"]), num(ans.get(rule["on"])), num(ans.get(rule["resume"]))
        if stop == "never":
            return FAIL
        stop = num(stop)
        if None in (stop, on, res):
            return UNS
        ok = stop < on and res - stop >= 0.5 and res >= on - rule["tol"]
        return PASS if ok else FAIL
    if t == "concurrent":
        ts = [num(ans.get(k)) for k in rule["times"]]
        return UNS if None in ts else (PASS if max(ts) - min(ts) <= rule["max_spread"] else FAIL)
    if t == "merge_trigger":
        # the node must fire once enough inputs have arrived (not before): at the trigger time the number of
        # arrived inputs satisfies the rule; arrival, not the start of motion, is what counts
        tn = ans.get(rule["node"])
        if tn == "never":
            return NA
        tn = num(tn)
        if tn is None:
            return UNS
        need = {"AND": rule["n"], "OR": 1}.get(rule["rule"], rule["k"])
        arrived = unknown = 0
        for k in rule["arrive"]:
            a = ans.get(k)
            if a == "never":
                continue
            x = num(a)
            if x is None:
                unknown += 1
            elif x <= tn + rule["tol"]:
                arrived += 1
        if arrived >= need:
            return PASS
        return FAIL if arrived + unknown < need else UNS
    if t == "merge_total":
        n, node = num(ans.get(q["qid"])), ans.get(f"C1_{rule['node']}")
        if n is None or node not in ("occurred", "did_not_occur"):
            return UNS
        fired = node == "occurred"
        return PASS if fired == (n >= rule["k"]) else FAIL
    raise ValueError(t)


def judge_verdicts(q_list, ans):
    v = {}
    for q in q_list:
        if q.get("aux"):
            v[q["qid"]] = NA
        elif q.get("rule"):
            v[q["qid"]] = rule_verdict(q, ans)
        else:
            a = ans.get(q["qid"])
            v[q["qid"]] = PASS if a in q["expect"] else FAIL if a in q["violation"] else UNS
    return v


def topo(task):
    indeg = collections.Counter(ed["to"] for ed in task["edges"])
    order, ready = [], [e["id"] for e in task["events"] if indeg[e["id"]] == 0]
    while ready:
        e = ready.pop(0)
        order.append(e)
        for ed in task["edges"]:
            if ed["from"] == e:
                indeg[ed["to"]] -= 1
                if indeg[ed["to"]] == 0:
                    ready.append(ed["to"])
    return order


def score_video(task, per_judge):
    qs = generate(task)
    answers = {j: resolve_judge(recs, qs) for j, recs in per_judge.items()}
    jv = {j: judge_verdicts(qs, a) for j, a in answers.items()}

    def answered(j, q):
        """A judge takes part in a verdict only if it answered the question (or its inputs)."""
        if q.get("rule"):
            keys = [v for k, v in q["rule"].items() if isinstance(v, str) and v.startswith(("T_", "C1_"))]
            keys += [k for k in q["rule"].get("times", [])] + ([q["qid"]] if q["rule"]["type"] == "merge_total" else [])
            return any(answers[j].get(k) not in (None, "missing") for k in keys)
        return answers[j].get(q["qid"]) not in (None, "missing")

    verdict = {}
    for q in qs:
        vs = [jv[j][q["qid"]] for j in jv if answered(j, q)] or [UNS]
        if all(x == NA for x in vs):
            verdict[q["qid"]] = NA
        elif len(set(vs)) == 1 and vs[0] in (PASS, FAIL):
            verdict[q["qid"]] = vs[0]
        else:
            verdict[q["qid"]] = UNS

    occurred = {}
    for e in task["events"]:
        c1, mv = verdict[f"C1_{e['id']}"], verdict.get(f"MV_{e['id']}")
        if mv is None or mv == NA or all(answers[j].get(f"MV_{e['id']}") in (None, "missing") for j in answers):
            occurred[e["id"]] = c1          # no displacement answer yet: occurrence question alone
        elif FAIL in (c1, mv):
            occurred[e["id"]] = FAIL        # claimed to happen but nothing visibly moved, or did not happen
        elif c1 == PASS and mv == PASS:
            occurred[e["id"]] = PASS
        else:
            occurred[e["id"]] = UNS
    for q in qs:
        if q.get("aux") or q["check"] == "C1":
            continue
        req = [occurred.get(e) for e in q["requires"]]
        if any(r == FAIL for r in req):
            verdict[q["qid"]] = NA
        elif any(r == UNS for r in req) and verdict[q["qid"]] != FAIL:
            verdict[q["qid"]] = UNS

    # ---- units: edges, merge nodes, arrivals at blockers, gated forbidden events, lifecycle ----
    merges = {m["node"]: m for m in task.get("merges", [])}

    def status(parts):
        vals = list(parts.values())
        if vals and all(v == PASS for v in vals):
            return "verified"
        return "broken" if FAIL in vals or NA in vals else "unscoreable"

    edges = []
    for ed in task["edges"]:
        if ed["to"] in merges:
            continue  # the inputs of a merge are judged together by its merge unit
        base = f"{ed['from']}_{ed['to']}"
        parts = {"C1_" + ed["from"]: occurred[ed["from"]], "C1_" + ed["to"]: occurred[ed["to"]]}
        for q in qs:
            if q.get("aux") or not q["core"]:
                continue
            if (q["item"] == base and q["check"] in EDGE_PARTS) or (q["check"] == "C3" and q["item"] == ed["to"]):
                parts[q["qid"]] = verdict[q["qid"]]
        # n/a parts only matter through the occurrence entries (an event that did not happen)
        parts = {k: v for k, v in parts.items() if not (v == NA and not k.startswith("C1_"))}
        edges.append({"edge": base, "from": ed["from"], "to": ed["to"], "status": status(parts), "parts": parts})
    merge_units = []
    for node in merges:
        parts = {"C1_" + node: occurred[node]}
        for qid in (f"C3_{node}_cause", f"F2_{node}_trigger", f"F2_{node}_valid"):
            if qid in verdict:
                parts[qid] = verdict[qid]
        merge_units.append({"unit": f"merge_{node}", "node": node, "status": status(parts), "parts": parts})
    reach_units = []
    for r in task.get("reach", []):
        parts = {"C1_" + r["from"]: occurred[r["from"]], f"RC_{r['id']}": verdict.get(f"RC_{r['id']}", UNS),
                 f"RC_{r['id']}_contact": verdict.get(f"RC_{r['id']}_contact", UNS)}
        reach_units.append({"unit": r["id"], "from": r["from"], "status": status(parts), "parts": parts})

    # chain: roots that occur; a merge node needs its merge unit and enough reached inputs; any other
    # event needs every incoming edge verified and its parents reached
    order = topo(task)
    inc = collections.defaultdict(list)
    for e in edges:
        inc[e["to"]].append(e)
    parents_of = collections.defaultdict(list)
    for ed in task["edges"]:
        parents_of[ed["to"]].append(ed["from"])
    mstat = {m["node"]: m["status"] for m in merge_units}
    depth_of, reached = {}, {}
    for e in order:
        depth_of[e] = 1 + max((depth_of[x] for x in parents_of[e]), default=0)
        if e in merges:
            mg = merges[e]
            need = {"AND": len(mg["inputs"]), "OR": 1}.get(mg["rule"], mg.get("k", len(mg["inputs"])))
            reached[e] = mstat[e] == "verified" and sum(reached.get(i, False) for i in mg["inputs"]) >= need
        elif not parents_of[e]:
            reached[e] = occurred[e] == PASS
        else:
            reached[e] = all(x["status"] == "verified" and reached[x["from"]] for x in inc[e])
    stages = max(depth_of.values())
    chain_depth = max((depth_of[e] for e in order if reached[e]), default=0)
    for r in reach_units:
        if r["status"] == "verified" and not reached[r["from"]]:
            r["status"] = "broken"  # arrived, but the stage that brought it there was not verified
        stages = max(stages, depth_of[r["from"]] + 1)
        if r["status"] == "verified":
            chain_depth = max(chain_depth, depth_of[r["from"]] + 1)
    rstat = {r["unit"]: r["status"] for r in reach_units}

    # a forbidden event is only tested if the stage it depends on happened, so a static video earns nothing
    forbidden = []
    for q in qs:
        if q["check"] not in ("C4", "C5"):
            continue
        gate = next((x.get("gated_by") for x in task.get("forbidden", []) if x["id"] == q["item"]), None)
        if gate is None:
            gs = None
        elif gate in rstat:
            gs = rstat[gate]
        else:
            gs = "verified" if reached.get(gate) else "unscoreable" if occurred.get(gate) == UNS else "broken"
        v = verdict[q["qid"]]
        st = ("verified" if v == PASS else "broken" if v == FAIL else "unscoreable") if gs in (None, "verified") else gs
        forbidden.append({"unit": q["qid"], "gated_by": gate, "gate_status": gs, "status": st})

    # pause/resume and wait are part of the causal structure of a pause_wait task;
    # n/a means the paused process or its resume never happened, which breaks the lifecycle
    lifecycle = [{"unit": q["qid"], "status": "verified" if verdict[q["qid"]] == PASS else
                  "broken" if verdict[q["qid"]] in (FAIL, NA) else "unscoreable"}
                 for q in qs if q["check"] in ("F3", "F4") and not q.get("aux")]
    units = ([e["status"] for e in edges] + [m["status"] for m in merge_units] + [r["status"] for r in reach_units]
             + [f["status"] for f in forbidden] + [l["status"] for l in lifecycle])
    causal_score = sum(x == "verified" for x in units) / len(units) if units else 0.0

    pending = sorted(edges, key=lambda x: order.index(x["to"])) + merge_units + reach_units
    first = next(({"edge": u.get("edge", u.get("unit")), "status": u["status"],
                   "parts": [k for k, v in u["parts"].items() if v in (FAIL, UNS, NA)]}
                  for u in pending if u["status"] != "verified"), None)

    # layers (scene reported separately)
    layers = {}
    for L, name in LAYER_NAMES.items():
        items = [q for q in qs if q["layer"] == L and q["core"] and not q.get("aux")]
        vs = [verdict[q["qid"]] for q in items]
        n_s = vs.count(PASS) + vs.count(FAIL)
        layers[name] = {"verdict": FAIL if FAIL in vs else UNS if UNS in vs else PASS if PASS in vs else NA,
                        "pass": vs.count(PASS), "fail": vs.count(FAIL), "unscoreable": vs.count(UNS),
                        "n/a": vs.count(NA), "pass_rate": round(vs.count(PASS) / n_s, 3) if n_s else None}
    scene_ok = all(verdict[q["qid"]] == PASS for q in qs if q["check"] in ("A1", "A3"))
    # realism is graded: per judge, the mean level over every still answer (1..5 -> 0..1) and the
    # share of defect checks answered "present"; judges are averaged, not required to agree.
    def pooled(qid):
        out = {}
        for j, recs in per_judge.items():
            vals = [r["answers"][qid]["answer"] for r in recs if r.get("rv", 0) >= 3 and qid in r["answers"]]
            out[j] = vals
        return out
    lv = {j: [int(a) for a in v if a in ("1", "2", "3", "4", "5")] for j, v in pooled("R_level").items()}
    lv = {j: v for j, v in lv.items() if v}
    realism_score = (sum((sum(v) / len(v) - 1) / 4 for v in lv.values()) / len(lv)) if lv else None
    level_mean = {j: round(sum(v) / len(v), 2) for j, v in lv.items()}
    dq = [q["qid"] for q in qs if q["check"] == "RD"]
    defects = {}
    for qid in dq:
        per = []
        for j, v in pooled(qid).items():
            v = [a for a in v if a in ("yes", "no", "not_present")]
            if v:
                per.append(sum(a == "yes" for a in v) / len(v))
        defects[qid[2:]] = round(sum(per) / len(per), 3) if per else None
    rm = [q for q in qs if q["check"] == "RM"]
    realism = {q["qid"][2:]: verdict[q["qid"]] for q in rm}
    motion_score = sum(verdict[q["qid"]] == PASS for q in rm) / len(rm) if rm else None
    strict = (all(x == "verified" for x in units) and verdict["C6_final"] == PASS
              and all(layers[k]["verdict"] in (PASS, NA) for k in ("event_physics", "control_flow")))

    return {"task_id": task["task_id"], "structure": task["structure"], "causal_score": round(causal_score, 3),
            "chain_depth": chain_depth, "stages": stages, "strict_success": strict, "scene_ok": scene_ok,
            "realism_score": None if realism_score is None else round(realism_score, 3), "realism": realism,
            "motion_score": None if motion_score is None else round(motion_score, 3),
            "realism_level": level_mean, "defects": defects,
            "edges": edges, "merges": merge_units, "reach": reach_units, "forbidden": forbidden, "lifecycle": lifecycle,
            "first_failure": first, "layers": layers,
            "questions": {q["qid"]: {"verdict": verdict[q["qid"]], "answers": {j: answers[j].get(q["qid"]) for j in answers},
                                     "judge_verdicts": {j: jv[j][q["qid"]] for j in jv},
                                     "check": q["check"], "layer": q["layer"], "core": q["core"],
                                     "derived": bool(q.get("derived")), "aux": bool(q.get("aux")),
                                     "text": q["text_a"], "expect": q["expect"]} for q in qs}}


def summarize(results):
    by_arm = collections.defaultdict(list)
    for r in results:
        by_arm[r["arm"]].append(r)
    out = {}
    for arm, rs in by_arm.items():
        n = len(rs)
        st = collections.Counter(e["status"] for r in rs for e in r["edges"] + r.get("merges", []) + r.get("reach", [])
                                 + r["forbidden"] + r.get("lifecycle", []))
        s = {"videos": n, "causal_score": round(sum(r["causal_score"] for r in rs) / n, 3),
             "depth_ratio": round(sum(r["chain_depth"] / r["stages"] for r in rs) / n, 3),
             "strict_success": sum(r["strict_success"] for r in rs), "scene_ok": sum(r["scene_ok"] for r in rs),
             "realism_score": round(sum(r["realism_score"] or 0 for r in rs) / n, 3),
             "motion_score": round(sum(r["motion_score"] or 0 for r in rs) / n, 3),
             "defects": {k: round(sum((r["defects"].get(k) or 0) for r in rs) / n, 3) for k in rs[0]["defects"]},
             "units": dict(st),
             "first_failure_parts": dict(collections.Counter(
                 (r["first_failure"]["parts"][0].split("_")[0] if r["first_failure"] and r["first_failure"]["parts"] else
                  "none" if not r["first_failure"] else r["first_failure"]["status"]) for r in rs)),
             "layers": {}}
        for name in LAYER_NAMES.values():
            p = sum(r["layers"][name]["pass"] for r in rs)
            f = sum(r["layers"][name]["fail"] for r in rs)
            u = sum(r["layers"][name]["unscoreable"] for r in rs)
            s["layers"][name] = {"pass_rate": round(p / (p + f), 3) if p + f else None,
                                 "unscoreable_rate": round(u / (p + f + u), 3) if p + f + u else None,
                                 "videos_layer_pass": sum(r["layers"][name]["verdict"] == PASS for r in rs)}
        out[arm] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--answers", nargs="+", required=True, help="ARM=answers.jsonl (several files per arm allowed)")
    ap.add_argument("--judges", nargs="*", default=None, help="restrict to these judge names")
    ap.add_argument("--mode", default="video")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tasks = {t["task_id"]: t for t in (json.loads(l) for l in args.tasks.read_text().splitlines() if l.strip())}
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    for spec in args.answers:
        arm, path = spec.split("=", 1)
        for l in Path(path).read_text().splitlines():
            r = json.loads(l)
            if r["mode"] != args.mode or (args.judges and r["judge"] not in args.judges):
                continue
            grouped[(arm, r["video"])][r["judge"]].append(r)
    results = []
    for (arm, video), per_judge in sorted(grouped.items()):
        task_id = video.split("__")[0].removesuffix(".mp4")
        res = score_video(tasks[task_id], per_judge)
        res.update(arm=arm, video=video, judges=sorted(per_judge))
        results.append(res)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize(results)
    args.out.write_text(json.dumps({"summary": summary, "videos": results}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
