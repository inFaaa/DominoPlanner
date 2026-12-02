"""Generate the judge's questions from a task graph (spec 3.2 and 4).

Questions measure rather than confirm. The judge reads event start times off
the frame stamps, names what made each triggered event start (a choice among
the true cause, distractor objects, "nothing visible" and "something else"),
and reports the contact state at the moment of each handoff. Order, delay,
concurrency and resume timing are computed by the scorer from the times, so
they are not yes/no questions the judge can simply agree with.

Every question carries the layer and check it feeds, two phrasings, its
options (with meanings for choice questions), the answers a correct video
gives (`expect`), the answers that count as a violation (`violation`), and the
events that must have occurred for it to apply (`requires`). Anything outside
expect and violation (e.g. cannot_tell) is unscoreable.
"""
import re

from schema import OPT, PHYSICS, GENERIC_PHYSICS, TIMING, VIEW_QUESTION

LAYER_OF = {"C1": 1, "C2": 1, "C3": 1, "C4": 1, "C5": 1, "C6": 1, "P1": 2, "P2": 2,
            "H1": 3, "H2": 3, "H3": 3, "H4": 3, "H5": 3,
            "F1": 4, "F2": 4, "F3": 4, "F4": 4, "F5": 4, "A1": 5, "A2": 5, "A3": 5, "T": 1, "RA": 6, "RD": 6, "RM": 6, "MV": 1, "RC": 1, "AR": 4}

MOVE = {"none": "it does not move or change at all", "slight": "it moves or changes only slightly (less than its own size)",
        "clear": "it clearly moves or changes (more than its own size, or fully completes the change)", "cannot_tell": "cannot tell"}

# Realism axis (independent of the task graph). Each item is a forced choice
# between what real footage looks like and what a render or a generated clip
# looks like, so a judge cannot pass a CG render by agreeing with a question.
LEVELS = {
    "1": "obviously computer graphics: simple untextured or flat-shaded shapes",
    "2": "a decent 3D render: textures and lighting present but clearly computer-generated",
    "3": "a high-quality render: could pass at a glance but has clear CG tells",
    "4": "looks like a real photograph with small tells (too clean, waxy or overly smooth surfaces, slightly odd shadows)",
    "5": "indistinguishable from a real photograph",
    "cannot_tell": "cannot tell",
}
NA_OPT = {"yes": "yes", "no": "no", "not_present": "there is no such material in the image", "cannot_tell": "cannot tell"}
REALISM = [
    # (key, check, view, text_a, text_b, options, expect, violation)
    # view "still": asked on single frames, so motion cannot sway it (appearance realism)
    # view "video": asked on the whole clip (appearance consistency, motion naturalness)
    ("level", "RA", "still", "How photorealistic is this image? Choose the level that fits best.",
     "Rate this picture's photorealism using the levels below.", LEVELS, ["4", "5"], ["1", "2", "3"]),
    ("d_plastic", "RD", "still", "Do surfaces look plastic, waxy or overly smooth, without natural wear or texture?",
     "Are the materials suspiciously clean, plasticky or waxy?", "yesno_d", ["no"], ["yes"]),
    ("d_shadow", "RD", "still", "Are contact shadows missing or wrong where objects touch surfaces?",
     "Where objects rest on or touch something, are the shadows absent or inconsistent?", "yesno_d", ["no"], ["yes"]),
    ("d_float", "RD", "still", "Do any objects look weightless or floating, not resting naturally on what supports them?",
     "Does anything seem to hover or lack weight instead of sitting on its support?", "yesno_d", ["no"], ["yes"]),
    ("d_texture", "RD", "still", "Are there repeated, tiled or procedural-looking textures?",
     "Do you notice tiling, repetition or procedural patterns in the textures?", "yesno_d", ["no"], ["yes"]),
    ("d_warp", "RD", "still", "Is any geometry warped, melted, bent or malformed (for example wobbly edges or fused objects)?",
     "Do any objects have distorted, melted or impossible shapes?", "yesno_d", ["no"], ["yes"]),
    ("d_fluid", "RD", "still", "If there is water, sand or smoke, does it look fake (gel-like, solid, painted or CG)?",
     "Does any liquid, granular material or smoke look unnatural?", NA_OPT, ["no", "not_present"], ["yes"]),
    ("consistency", "RM", "video", "Do objects keep the same texture, colour and shape from frame to frame, without flickering or changing?",
     "Over the clip, does every object keep a stable look (same colour, texture and shape) with no flicker?", "yesno_c", ["yes"], ["no"]),
    ("motion", "RM", "video", "How does the motion of the objects look?",
     "Watch how the objects move. Which describes the motion?",
     {"natural": "natural, like real objects with weight, bounce and friction",
      "animated": "mechanical or keyframed, like a computer animation (constant speeds, abrupt starts and stops)",
      "cannot_tell": "cannot tell"}, ["natural"], ["animated"]),
]

TIME_OPTIONS = ["<seconds>", "never", "cannot_tell"]
ANOMALY = {
    "physically_normal": "moves in a physically normal way",
    "jumps_or_teleports": "jumps, teleports or moves discontinuously",
    "passes_through": "passes through another object or the surface",
    "defies_gravity": "floats or moves against gravity without a reason",
    "changes_identity": "changes shape, size or identity, appears or disappears",
    "cannot_tell": "cannot tell",
}
CONTACT = {
    "touching": "they are touching or A is pressing on B",
    "gap": "there is a visible gap between them (nothing is touching B)",
    "overlapping": "they overlap or pass into each other",
    "cannot_tell": "cannot tell",
}


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"^the ", "", text.lower())).strip("_")


def _q(qs, qid, check, kind, a, b, expect, violation, requires=(), item=None, core=True, **extra):
    if kind == "time":
        typ, options = "time", TIME_OPTIONS
    elif isinstance(kind, dict):
        typ, options = "choice", list(kind)
        extra["option_text"] = kind
    elif isinstance(kind, list):
        typ, options = "count", kind
    else:
        typ, options = kind, OPT[kind]
    q = {"qid": qid, "check": check, "layer": LAYER_OF[check], "type": typ, "options": options,
         "text_a": a, "text_b": b, "expect": list(expect), "violation": list(violation),
         "requires": list(requires), "item": item, "core": core}
    q.update(extra)
    qs.append(q)


def counts(n):
    return [str(i) for i in range(n + 1)] + ["cannot_tell"]


def cause_options(task, B, parents):
    """True causes first, then up to two distractor objects, then the generic answers."""
    names = {e["name"]: e for e in task["entities"]}
    opts, expect = {}, []
    for A in parents:
        k = slug(A["subject"])
        opts[k] = A["subject"]
        expect.append(k)
    if len(parents) > 1:
        opts["several_together"] = "several of the above together"
        expect.append("several_together")
    involved = {A["subject"] for A in parents} | {B["subject"]}
    for name in names:
        if name not in involved and len(opts) < len(parents) + 3:
            opts[slug(name)] = name
    opts["nothing_visible"] = "nothing visible touches, pushes or reaches it; it starts by itself"
    opts["something_else"] = "something else not listed"
    opts["cannot_tell"] = "cannot tell"
    violation = [k for k in opts if k not in expect and k != "cannot_tell"]
    return opts, expect, violation


def generate(task):
    qs = []
    ev = {e["id"]: e for e in task["events"]}
    twin = task.get("variant") == "twin"
    parents = {e: [ev[ed["from"]] for ed in task["edges"] if ed["to"] == e] for e in ev}
    in_edge = {(ed["from"], ed["to"]): ed for ed in task["edges"]}

    # ---- layer 5: scene (reported separately, not in the main score) ----
    for e in task["entities"]:
        _q(qs, f"A1_{e['id']}", "A1", "yesno", f"Is {e['name']} visible in the video?",
           f"Can you see {e['name']} anywhere in the video?", ["yes"], ["no"], item=e["id"])
    _q(qs, "A3_view", "A3", "yesno", VIEW_QUESTION[task["view"]],
       "Does the camera stay fixed in the required view for the whole clip, with nothing important leaving the frame?", ["yes"], ["no"])
    for key, chk, view, a, b, opts, exp, viol in REALISM:
        if opts in ("yesno_d", "yesno_c"):
            opts = "yesno"
        _q(qs, f"R_{key}", chk, opts, a, b, exp, viol, item="realism", view=view)

    # ---- layer 1: occurrence, start times, cause attribution ----
    for e in task["events"]:
        _q(qs, f"C1_{e['id']}", "C1", "occ", f"Does this happen in the video: {e['desc']}?",
           f"In the video, is it shown that {e['desc']}?", ["occurred"], ["did_not_occur"], item=e["id"])
        trig = parents[e["id"]][0]["desc"] if parents[e["id"]] else None
        when = f"After this happens: {trig}. " if (trig and e.get("class") in ("resume", "restart")) else ""
        span = "after that" if when else "during the clip"
        _q(qs, f"MV_{e['id']}", "MV", MOVE,
           f"{when}How much does {e['subject']} move or change {span}?",
           f"{when}Measure the motion: how far does {e['subject']} actually travel or change {span}?",
           ["clear"], ["none", "slight"], item=e["id"], core=False, aux_occ=True)
        _q(qs, f"T_{e['id']}_start", "T", "time", f"At what time does this begin: {e['desc']}?",
           f"Reading the time stamps, when does this first start: {e['desc']}?", [], [],
           requires=[e["id"]], item=e["id"], core=False, aux=True)
        if e.get("start") == "triggered" and parents[e["id"]]:
            opts, exp, viol = cause_options(task, e, parents[e["id"]])
            _q(qs, f"C3_{e['id']}_cause", "C3", opts,
               f"What makes {e['subject']} start to move (or change)? Look at the moment it starts.",
               f"Right when {e['subject']} begins to move (or change), what is acting on it?",
               exp, viol, requires=[e["id"]], item=e["id"])
    # ---- twins: the arrival at the blocker must actually happen (the trial was executed) ----
    for r in task.get("reach", []):
        A = ev[r["from"]]
        _q(qs, f"RC_{r['id']}", "RC", "occ", f"Does this happen in the video: {r['desc']}?",
           f"In the video, is it shown that {r['desc']}?", ["occurred"], ["did_not_occur"], requires=[A["id"]], item=r["id"])
        _q(qs, f"T_{r['id']}_time", "RC", "time", f"At what time does {A['subject']} reach {r['subject']}?",
           f"Reading the time stamps, when does {A['subject']} first reach {r['subject']}?", [], [],
           requires=[A["id"]], item=r["id"], core=False, aux=True)
        _q(qs, f"RC_{r['id']}_contact", "RC", CONTACT,
           f"At the moment {A['subject']} reaches {r['subject']}, what is the state between {A['subject']} (A) and {r['subject']} (B)?",
           f"Look at the instant {A['subject']} arrives at {r['subject']}. Between {A['subject']} (A) and {r['subject']} (B):",
           ["touching"], ["gap", "overlapping"], requires=[A["id"]], item=r["id"])
    for f in task.get("forbidden", []):
        chk = "C5" if twin else "C4"
        _q(qs, f"{chk}_{f['id']}", chk, "occ", f"Does this happen in the video: {f['desc']}?",
           f"In the video, is it shown that {f['desc']}?", ["did_not_occur"], ["occurred"], item=f["id"])
    _q(qs, "C6_final", "C6", "final", f"At the end of the video, is this the final state: {task['final']['desc']}?",
       f"Does the video end with this situation, and does it stay that way: {task['final']['desc']}?",
       ["reached_and_held"], ["reached_then_broken", "not_reached"])

    # ---- per edge: order (derived), handoff timing and contact ----
    for ed in task["edges"]:
        A, B = ev[ed["from"]], ev[ed["to"]]
        base = f"{ed['from']}_{ed['to']}"
        _q(qs, f"C2_{base}_order", "C2", "time", "", "", [], [], requires=[A["id"], B["id"]], item=base,
           derived=True, rule={"type": "order", "a": f"T_{A['id']}_start", "b": f"T_{B['id']}_start", "tol": 0.25})
        if ed["handoff"] in TIMING:
            ta, _, window = TIMING[ed["handoff"]]
            ta = ta.format(A=A["subject"], B=B["subject"])
            _q(qs, f"T_{base}_reach", "H3", "time", ta, "Reading the time stamps: " + ta[0].lower() + ta[1:],
               [], [], requires=[A["id"], B["id"]], item=base, core=False, aux=True)
            _q(qs, f"H3_{base}_delay", "H3", "time", "", "", [], [], requires=[A["id"], B["id"]], item=base,
               derived=True, rule={"type": "timing", "ref": f"T_{base}_reach", "qid": f"T_{B['id']}_start",
                                   "window": list(window)})
        if ed["handoff"] == "contact":
            _q(qs, f"H2_{base}_contact", "H2", CONTACT,
               f"At the moment {B['subject']} starts to move, what is the state between {A['subject']} (A) and {B['subject']} (B)?",
               f"Look at the instant {B['subject']} begins moving. Between {A['subject']} (A) and {B['subject']} (B):",
               ["touching"], ["gap", "overlapping"], requires=[A["id"], B["id"]], item=base)
        _q(qs, f"H4_{base}_direction", "H4", "yesno",
           f"Does {B['subject']} move the way being pushed or released by {A['subject']} would make it move?",
           f"Is the direction of {B['subject']}'s motion consistent with what {A['subject']} did to it?",
           ["yes"], ["no"], requires=[A["id"], B["id"]], item=base, core=False)

    # ---- layer 2: physics within events ----
    for e in task["events"]:
        _q(qs, f"P1_{e['id']}_anomaly", "P1", ANOMALY,
           f"Which best describes how {e['subject']} moves or changes?",
           f"Watching only {e['subject']}: which of these describes its motion?",
           ["physically_normal"], [k for k in ANOMALY if k not in ("physically_normal", "cannot_tell")],
           requires=[e["id"]], item=e["id"])
        for key, level, tmpl, exp in PHYSICS[e["physics"]]:
            if level != "core":
                continue
            text = tmpl.format(X=e["subject"])
            _q(qs, f"P2_{e['id']}_{key}", "P2", "yesno", text,
               "Watching " + e["subject"] + " closely: " + text[0].lower() + text[1:],
               [exp], ["no" if exp == "yes" else "yes"], requires=[e["id"]], item=e["id"], core=False)
    for key, level, text, exp in GENERIC_PHYSICS:
        if level == "core":
            _q(qs, f"P1_all_{key}", "P1", "yesno", text, "Over the whole clip: " + text[0].lower() + text[1:],
               [exp], ["no" if exp == "yes" else "yes"], item="all")

    # ---- layer 4: control flow ----
    for fk in task.get("forks", []):
        names = "; ".join(ev[b]["subject"] for b in fk["branches"])
        n = len(fk["branches"])
        exp = [str(n)] if fk["rule"] in ("AND", "partition") else (["1"] if fk["rule"] == "XOR" else [str(i) for i in range(1, n + 1)])
        _q(qs, f"F1_{fk['at']}", "F1", counts(n),
           f"After {ev[fk['at']]['desc']}, how many of these start moving: {names}?",
           f"Count how many of these get going once {ev[fk['at']]['desc']}: {names}.",
           exp, [c for c in counts(n) if c not in exp and c != "cannot_tell"], requires=[fk["at"]], item=fk["at"])
    for mg in task.get("merges", []):
        names = "; ".join(ev[i]["subject"] for i in mg["inputs"])
        n = len(mg["inputs"])
        k = mg.get("k", n if mg["rule"] == "AND" else 1)
        _q(qs, f"F2_{mg['node']}_at", "F2", counts(n),
           f"At the moment {ev[mg['node']]['desc']}, how many of these have already arrived: {names}?",
           f"Just as {ev[mg['node']]['desc']}, count how many of these are already in place: {names}.",
           [str(i) for i in range(k, n + 1)], [str(i) for i in range(0, k)], requires=[mg["node"]], item=mg["node"])
        arrive = mg.get("arrive") or {}
        for i in mg["inputs"]:
            if arrive.get(i):
                _q(qs, f"T_{i}_arrive", "AR", "time", f"At what time does this happen: {arrive[i]}?",
                   f"Reading the time stamps, when is this the case: {arrive[i]}?", [], [],
                   requires=[i], item=mg["node"], core=False, aux=True)
        if all(arrive.get(i) for i in mg["inputs"]):
            _q(qs, f"F2_{mg['node']}_trigger", "F2", "time", "", "", [], [], requires=[mg["node"]], item=mg["node"],
               derived=True, rule={"type": "merge_trigger", "rule": mg["rule"], "k": k, "n": n,
                                   "arrive": [f"T_{i}_arrive" for i in mg["inputs"]], "node": f"T_{mg['node']}_start",
                                   "tol": 0.25})
        if mg.get("visible"):
            keep = mg["validity"] in ("latched", "coincident")
            _q(qs, f"F2_{mg['node']}_valid", "F2", "yesno",
               f"When {ev[mg['node']]['desc']}, is this true: {mg['visible']}?",
               f"Right as {ev[mg['node']]['desc']}, check: {mg['visible']}. Is that the case?",
               ["yes"] if keep else ["no"], ["no"] if keep else ["yes"], requires=[mg["node"]], item=mg["node"])
        _q(qs, f"F2_{mg['node']}_total", "F2", counts(n),
           f"By the end of the video, how many of these have arrived: {names}?",
           f"Count how many of these get to their destination during the clip: {names}.",
           [c for c in counts(n) if c != "cannot_tell"], [], item=mg["node"],
           rule={"type": "merge_total", "k": k, "node": mg["node"]})
    for lc in task.get("lifecycle", []):
        p, r, on = ev[lc["process"]], ev[lc["resume"]], ev[lc["resume_on"]]
        if lc["kind"] == "pause":
            _q(qs, f"T_{p['id']}_stop", "F3", "time", f"At what time does {p['subject']} stop partway and stay still?",
               f"Reading the time stamps, when does {p['subject']} come to a halt partway?", [], [],
               requires=[p["id"]], item=p["id"], core=False, aux=True)
            _q(qs, f"F3_{p['id']}_frozen", "F3", "yesno",
               f"While {p['subject']} is stopped, and before {on['desc']}, does it keep creeping forward?",
               f"Before {on['desc']}, does {p['subject']} advance at all while it is supposed to be held?",
               ["no"], ["yes"], requires=[p["id"]], item=p["id"])
            _q(qs, f"F3_{p['id']}_resume", "F3", "time", "", "", [], [], requires=[p["id"], r["id"], on["id"]],
               item=p["id"], derived=True,
               rule={"type": "resume", "stop": f"T_{p['id']}_stop", "on": f"T_{on['id']}_start",
                     "resume": f"T_{r['id']}_start", "tol": 0.25})
        elif lc["kind"] == "wait":
            _q(qs, f"F4_{p['id']}_held", "F4", "yesno", f"While waiting, does this stay true: {lc['held']}?",
               f"During the wait, check: {lc['held']}. Is that maintained?", ["yes"], ["no"], requires=[p["id"]], item=p["id"])
    for grp in task.get("concurrent", []):
        _q(qs, "F5_" + "_".join(grp), "F5", "time", "", "", [], [], requires=list(grp), item="_".join(grp),
           derived=True, rule={"type": "concurrent", "times": [f"T_{i}_start" for i in grp], "max_spread": 1.0})
    return qs


def asked(qs):
    """Questions actually sent to the judge (derived ones are computed by the scorer)."""
    return [q for q in qs if not q.get("derived")]


if __name__ == "__main__":
    import json, sys, collections
    for line in open(sys.argv[1]):
        t = json.loads(line)
        qs = generate(t)
        print(t["task_id"], len(asked(qs)), "asked,", len(qs) - len(asked(qs)), "derived",
              dict(collections.Counter(q["check"] for q in qs)))
