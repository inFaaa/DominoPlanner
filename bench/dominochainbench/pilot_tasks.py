"""Seven pilot tasks for DominoChainBench v4, one per structure, plus one
near-miss counterfactual. Written out by hand so the owner can check each one."""
import json
from schema import VIEW_TEXT

def ent(i, name, material):
    return {"id": i, "name": name, "material": material}

def ev(i, subject, desc, physics, material, cls="occur", start=None, branch=None):
    e = {"id": i, "subject": subject, "desc": desc, "physics": physics, "material": material, "class": cls}
    if start: e["start"] = start
    if branch: e["branch"] = branch
    return e

def task(tid, structure, body, view, duration, entities, events, edges, final, **kw):
    t = {"task_id": tid, "structure": structure, "view": view, "duration_s": duration,
         "prompt": body.strip() + " " + VIEW_TEXT[view],
         "entities": entities, "events": events,
         "edges": [{"from": a, "to": b, "handoff": h} for a, b, h in edges],
         "forks": kw.get("forks", []), "merges": kw.get("merges", []),
         "lifecycle": kw.get("lifecycle", []), "concurrent": kw.get("concurrent", []),
         "forbidden": kw.get("forbidden", []), "reach": kw.get("reach", []), "final": final,
         "twin": kw.get("twin"), "variant": kw.get("variant", "normal")}
    return t

TASKS = []

# 1. single collision
TASKS.append(task("p01", "single_collision",
    "A heavy steel ball rolls along a flat wooden table toward a tall red wooden block standing upright. "
    "A small green cube sits on the table well away from the ball's path. The ball strikes the red block and the block tips over.",
    "side", 5,
    [ent("ball", "the steel ball", "rigid"), ent("block", "the tall red block", "rigid"), ent("cube", "the green cube", "rigid")],
    [ev("e1", "the steel ball", "the steel ball rolls along the table", "roll_slide", "rigid", "start", "initial"),
     ev("e2", "the tall red block", "the tall red block tips over", "single_topple", "rigid", "start", "triggered")],
    [("e1", "e2", "contact")],
    {"desc": "the red block lies on the table and the green cube has not moved", "event": "e2"},
    forbidden=[{"id": "f1", "subject": "the green cube", "desc": "the green cube moves", "gated_by": "e2"}]))

# 2. serial chain
TASKS.append(task("p02", "serial_chain",
    "A row of eight white dominoes stands on a table. The first domino is tipped and the row falls; the last domino strikes "
    "a red ball resting at the top of a short ramp, the ball rolls down the ramp, and it hits a small brass bell on a stand, making the bell swing.",
    "side", 10,
    [ent("dominoes", "the row of white dominoes", "rigid"), ent("ball", "the red ball", "rigid"), ent("bell", "the brass bell", "rigid")],
    [ev("e1", "the row of white dominoes", "the white dominoes fall", "rigid_topple", "rigid", "start", "initial"),
     ev("e2", "the red ball", "the red ball rolls down the ramp", "roll_slide", "rigid", "start", "triggered"),
     ev("e3", "the brass bell", "the brass bell swings", "rotate_part", "rigid", "start", "triggered")],
    [("e1", "e2", "contact"), ("e2", "e3", "contact")],
    {"desc": "all dominoes are down, the ball is at the bottom of the ramp and the bell has swung", "event": "e3"}))

# 3. fork (AND, three branches)
TASKS.append(task("p03", "fork",
    "A rolling wooden ball strikes a wide paddle at the head of three parallel tracks. The paddle releases three marbles at once, "
    "a red marble, a blue marble and a green marble, and each marble rolls to the end of its own track.",
    "side", 10,
    [ent("ball", "the wooden ball", "rigid"), ent("paddle", "the wide paddle", "rigid"),
     ent("red", "the red marble", "rigid"), ent("blue", "the blue marble", "rigid"), ent("green", "the green marble", "rigid")],
    [ev("e1", "the wooden ball", "the wooden ball rolls toward the paddle", "roll_slide", "rigid", "start", "initial"),
     ev("e2", "the wide paddle", "the paddle swings", "rotate_part", "rigid", "start", "triggered"),
     ev("e3", "the red marble", "the red marble rolls along its track", "roll_slide", "rigid", "start", "triggered", "red"),
     ev("e4", "the blue marble", "the blue marble rolls along its track", "roll_slide", "rigid", "start", "triggered", "blue"),
     ev("e5", "the green marble", "the green marble rolls along its track", "roll_slide", "rigid", "start", "triggered", "green")],
    [("e1", "e2", "contact"), ("e2", "e3", "support_removal"), ("e2", "e4", "support_removal"), ("e2", "e5", "support_removal")],
    {"desc": "all three marbles are at the ends of their tracks", "event": "e5"},
    forks=[{"at": "e2", "rule": "AND", "branches": ["e3", "e4", "e5"], "resource": "broadcast"}],
    concurrent=[["e3", "e4", "e5"]]))

# 4. merge (2-of-3)
TASKS.append(task("p04", "merge",
    "Three metal weights slide down three separate chutes onto the left pan of a balance scale. Two weights on the pan are heavy "
    "enough to tip the balance; one weight alone is not. The right arm of the balance rises and lifts a small wooden gate.",
    "side", 10,
    [ent("w1", "the first weight", "rigid"), ent("w2", "the second weight", "rigid"), ent("w3", "the third weight", "rigid"),
     ent("balance", "the balance scale", "rigid"), ent("gate", "the wooden gate", "rigid")],
    [ev("e1", "the first weight", "the first weight slides down its chute onto the pan", "roll_slide", "rigid", "start", "initial"),
     ev("e2", "the second weight", "the second weight slides down its chute onto the pan", "roll_slide", "rigid", "start", "initial"),
     ev("e3", "the third weight", "the third weight slides down its chute onto the pan", "roll_slide", "rigid", "start", "initial"),
     ev("e4", "the balance scale", "the balance scale tips", "rotate_part", "rigid", "start", "triggered"),
     ev("e5", "the wooden gate", "the wooden gate lifts", "rotate_part", "rigid", "start", "triggered")],
    [("e1", "e4", "threshold"), ("e2", "e4", "threshold"), ("e3", "e4", "threshold"), ("e4", "e5", "contact")],
    {"desc": "the balance is tipped and the gate is raised", "event": "e5"},
    merges=[{"node": "e4", "rule": "k_of_n", "k": 2, "inputs": ["e1", "e2", "e3"], "validity": "latched",
             "visible": "the weights that arrived stay on the pan",
             "arrive": {"e1": "the first weight lands on the pan", "e2": "the second weight lands on the pan",
                        "e3": "the third weight lands on the pan"}}]))

# 5. pause and resume
TASKS.append(task("p05", "pause_wait",
    "A red ball rolls along a track and is stopped by a small hinged gate across the track. Beside the track, a row of black dominoes "
    "falls, and the last domino hits the gate's lever, which lifts the gate. The red ball continues rolling from where it stopped to the end of the track.",
    "side", 10,
    [ent("ball", "the red ball", "rigid"), ent("gate", "the hinged gate", "rigid"), ent("dominoes", "the row of black dominoes", "rigid")],
    [ev("e1", "the red ball", "the red ball rolls along the track to the gate", "roll_slide", "rigid", "start", "initial"),
     ev("e2", "the row of black dominoes", "the black dominoes fall", "rigid_topple", "rigid", "start", "initial"),
     ev("e3", "the hinged gate", "the hinged gate lifts", "rotate_part", "rigid", "start", "triggered"),
     ev("e4", "the red ball", "the red ball rolls again past the gate", "roll_slide", "rigid", "resume", "triggered")],
    [("e2", "e3", "contact"), ("e3", "e4", "support_removal")],
    {"desc": "the red ball is at the end of the track", "event": "e4"},
    lifecycle=[{"kind": "pause", "process": "e1", "resume": "e4", "resume_on": "e3",
                "held": "the red ball stays in place against the gate"}],
    concurrent=[["e2", "e1"]]))

# 6. cross-material chain
CHAIN = ("A row of dominoes falls and the last domino hits a wooden ball. The ball rolls into a small dam gate holding back a tank of "
         "blue water and knocks the gate open. The blue water flows out into a channel and reaches a cork float, the rising cork pushes up "
         "a valve lever on a glass box, and white smoke from a cartridge fills the glass box.")
chain_entities = [ent("dominoes", "the row of dominoes", "rigid"), ent("ball", "the wooden ball", "rigid"),
                  ent("gate", "the dam gate", "rigid"), ent("water", "the blue water", "liquid"),
                  ent("cork", "the cork float", "rigid"), ent("valve", "the valve lever", "rigid"),
                  ent("smoke", "the white smoke", "gas")]
chain_events = [ev("e1", "the row of dominoes", "the dominoes fall", "rigid_topple", "rigid", "start", "initial"),
                ev("e2", "the wooden ball", "the wooden ball rolls toward the dam gate", "roll_slide", "rigid", "start", "triggered"),
                ev("e3", "the dam gate", "the dam gate opens", "rotate_part", "rigid", "start", "triggered"),
                ev("e4", "the blue water", "the blue water flows out into the channel", "liquid_flow", "liquid", "start", "triggered"),
                ev("e5", "the cork float", "the cork float rises", "float_rise", "rigid", "start", "triggered"),
                ev("e6", "the valve lever", "the valve lever moves up", "rotate_part", "rigid", "start", "triggered"),
                ev("e7", "the white smoke", "white smoke fills the glass box", "gas_fill", "gas", "start", "triggered")]
chain_edges = [("e1", "e2", "contact"), ("e2", "e3", "contact"), ("e3", "e4", "support_removal"),
               ("e4", "e5", "medium_transfer"), ("e5", "e6", "contact"), ("e6", "e7", "support_removal")]
TASKS.append(task("p06", "cross_material", CHAIN, "side", 10, chain_entities, chain_events, chain_edges,
                  {"desc": "the glass box is full of white smoke", "event": "e7"}, twin="p07"))

# 7. near-miss counterfactual of p06: the dam gate is bolted shut
twin_body = CHAIN.replace("and knocks the gate open.", "but the gate is bolted shut and does not open.").replace(
    "The blue water flows out into a channel and reaches a cork float, the rising cork pushes up a valve lever on a glass box, and white smoke from a cartridge fills the glass box.",
    "Beyond the gate there is a dry channel with a cork float, a valve lever on a glass box, and a smoke cartridge.")
TASKS.append(task("p07", "cross_material", twin_body, "side", 10, chain_entities, chain_events[:2],
                  [("e1", "e2", "contact")],
                  {"desc": "the gate is still closed, the channel is dry and the glass box has no smoke", "event": "e2"},
                  forbidden=[{"id": "f1", "subject": "the dam gate", "desc": "the dam gate opens", "gated_by": "r1"},
                             {"id": "f2", "subject": "the blue water", "desc": "blue water flows out into the channel", "gated_by": "r1"},
                             {"id": "f3", "subject": "the cork float", "desc": "the cork float rises", "gated_by": "r1"},
                             {"id": "f4", "subject": "the white smoke", "desc": "white smoke appears in the glass box", "gated_by": "r1"}],
                  reach=[{"id": "r1", "from": "e2", "subject": "the dam gate",
                          "desc": "the wooden ball hits the bolted dam gate, which stays shut"}],
                  twin="p06", variant="twin"))

if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "pilot_tasks.jsonl"
    with open(out, "w") as f:
        for t in TASKS:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(len(TASKS), "tasks ->", out)
    for t in TASKS:
        print(t["task_id"], t["structure"], t["duration_s"], "s |", t["prompt"][:90])
