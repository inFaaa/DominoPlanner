"""Contact evaluation (prototype): geometry from detection and segmentation, plus VLM on zoomed crops.

For every contact edge A -> B of a task:
  geometry  Grounding DINO finds A and B by name (8 fps); the contact time is when their boxes first
            meet and B's onset is when B's box starts to move. Around the contact, GrabCut segments both
            objects inside their boxes on every frame, giving
              gap          distance between the two silhouettes at B's onset / B's size
              penetration  overlap of the silhouettes during the contact / the smaller silhouette
              height       where on B the contact point is (0 = bottom, 1 = top)
              stability    spread of the gap while they stay in contact, and touch/separate flips
  vlm       the contact region is cropped and enlarged (12 fps, 0.5 s before to 1 s after the contact)
            and GPT-5.6 answers four questions (plausible contact location, gap, penetration, stability) in two
            phrasings with shuffled options, two samples each, majority vote
  combine   geometry and VLM must agree; a disagreement is unscoreable and listed for human review; when the VLM
            cannot tell and the geometry is reliable (both objects found, boxes met, onset detected) the geometry
            decides; an item the geometry cannot measure uses the VLM alone. Contact score = passed items / all items
  overlay   the onset frame with boxes, silhouettes, contact point and gap, for the report

  python contact_eval.py geom  --tasks T --video V... --out DIR    # GPU node: geometry, overlays, crops
  python contact_eval.py vlm   --tasks T --out DIR                 # login node: GPT-5.6 on the crops
  python contact_eval.py score --out DIR                           # combine -> contact_scores.json
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
WEIGHTS = "/path/to/DominoCoder/cache/weights/grounding-dino-base"
GAP_OK, PEN_OK, STAB_OK = 0.05, 0.05, 0.03


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return fr, fps


class Detector:
    def __init__(self):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        # the GPU nodes' cuDNN does not match this torch build (CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH);
        # the native convolution kernels are fine for a detector of this size
        torch.backends.cudnn.enabled = False
        self.proc = AutoProcessor.from_pretrained(WEIGHTS)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(WEIGHTS).to(self.dev).eval()

    def boxes(self, frame, names):
        """All candidate boxes per name, best first: {name: [(score, box), ...]}."""
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        text = ". ".join(names) + "."
        inp = self.proc(images=img, text=text, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            out = self.model(**inp)
        res = self.proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.2, text_threshold=0.2,
                                                               target_sizes=[img.size[::-1]])[0]
        cand = {n: [] for n in names}
        labels = res.get("text_labels", res.get("labels"))
        for box, score, lab in zip(res["boxes"].tolist(), res["scores"].tolist(), labels):
            for n in names:
                key = n.split()[-1]
                if key in str(lab) or str(lab) in n:
                    cand[n].append((score, box))
        return {n: sorted(v, key=lambda x: -x[0]) for n, v in cand.items()}


class Depth:
    """Relative depth (Depth Anything v2), to tell an occlusion (one object in front of the other) from penetration."""
    def __init__(self, dev):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        root = WEIGHTS.replace("grounding-dino-base", "depth-anything-v2-large")
        self.torch, self.dev = torch, dev
        self.proc = AutoImageProcessor.from_pretrained(root)
        self.model = AutoModelForDepthEstimation.from_pretrained(root).to(dev).eval()

    def __call__(self, frame):
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inp = self.proc(images=img, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            d = self.model(**inp).predicted_depth
        d = self.torch.nn.functional.interpolate(d[None], size=frame.shape[:2], mode="bilinear")[0, 0]
        return d.float().cpu().numpy()


MULTI = ("row", "dominoes", "marbles", "weights", "blocks", "balls", "pieces", "cubes")


def is_multi(name):
    return any(w in name for w in MULTI)


def pick(cands_a, cands_b, multi_a, multi_b):
    """Box for A and B in one frame: the best box, or for a row of objects the element nearest the other object."""
    if not cands_a or not cands_b:
        return (cands_a[0][1] if cands_a else None), (cands_b[0][1] if cands_b else None)
    a, b = cands_a[0][1], cands_b[0][1]
    if multi_a:
        a = min(cands_a[:6], key=lambda c: box_gap(c[1], b))[1]
    if multi_b:
        b = min(cands_b[:6], key=lambda c: box_gap(a, c[1]))[1]
    return a, b


def box_gap(a, b):
    if a is None or b is None:
        return None
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def grabcut(frame, box, pad=4):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w - 1, x1 + pad), min(h - 1, y1 + pad)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return np.zeros((h, w), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(frame, mask, (x0, y0, x1 - x0, y1 - y0), bg, fg, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.zeros((h, w), np.uint8)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)


def mask_gap(ma, mb):
    """Min distance between two silhouettes (0 if they touch or overlap) and the closest point pair."""
    if ma.sum() == 0 or mb.sum() == 0:
        return None, None
    dist = cv2.distanceTransform((1 - mb).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(ma)
    d = dist[ys, xs]
    i = int(d.argmin())
    return float(d[i]), (int(xs[i]), int(ys[i]))


def interp_boxes(series, n):
    """Fill missing boxes by nearest known box; returns list of length n."""
    known = [i for i, b in enumerate(series) if b is not None]
    if not known:
        return [None] * n
    return [series[min(known, key=lambda k: abs(k - i))] for i in range(n)]


def eval_edge(frames, fps, det, A, B, physics_b, depth=None):
    n = len(frames)
    step = max(1, int(round(fps / 8)))
    idx = list(range(0, n, step))
    boxA, boxB = [None] * n, [None] * n
    for i in idx:
        bx = det.boxes(frames[i], [A, B])
        boxA[i], boxB[i] = pick(bx[A], bx[B], is_multi(A), is_multi(B))
    boxA, boxB = interp_boxes(boxA, n), interp_boxes(boxB, n)
    if boxA[0] is None or boxB[0] is None:
        return {"found": False, "reason": "objects not detected"}
    W = frames[0].shape[1]
    gaps = [box_gap(boxA[i], boxB[i]) for i in idx]
    near = [i for i, g in zip(idx, gaps) if g is not None and g <= 0.02 * W]
    sizeB = max(1.0, min(boxB[0][2] - boxB[0][0], boxB[0][3] - boxB[0][1]))
    c0 = np.array([(boxB[0][0] + boxB[0][2]) / 2, (boxB[0][1] + boxB[0][3]) / 2])
    onset = next((i for i in idx if np.linalg.norm(np.array([(boxB[i][0] + boxB[i][2]) / 2, (boxB[i][1] + boxB[i][3]) / 2]) - c0)
                  > 0.08 * sizeB), None)
    t_c = near[0] if near else int(idx[int(np.argmin([g if g is not None else 1e9 for g in gaps]))])
    res = {"found": True, "contact_by_boxes": bool(near), "t_contact": round(t_c / fps, 2),
           "t_onset": None if onset is None else round(onset / fps, 2)}
    res["delay"] = None if onset is None else round((onset - t_c) / fps, 2)
    # silhouettes around the contact
    lo, hi = max(0, t_c - int(0.25 * fps)), min(n - 1, t_c + int(1.0 * fps))
    series = []
    for i in range(lo, hi + 1, max(1, step // 2)):
        ma, mb = grabcut(frames[i], boxA[i]), grabcut(frames[i], boxB[i])
        g, pt = mask_gap(ma, mb)
        inter = int((ma & mb).sum())
        pen = inter / max(1, min(int(ma.sum()), int(mb.sum())))
        if pen > PEN_OK and depth is not None:
            # overlapping silhouettes at clearly different depths are one object in front of the other
            dm = depth(frames[i])
            ra, rb = (ma & (1 - mb)).astype(bool), (mb & (1 - ma)).astype(bool)
            if ra.sum() > 20 and rb.sum() > 20:
                da, db = float(np.median(dm[ra])), float(np.median(dm[rb]))
                if abs(da - db) / max(abs(da), abs(db), 1e-6) > 0.12:
                    pen = 0.0
        series.append({"i": i, "gap": None if g is None else g / sizeB, "pen": pen, "pt": pt, "ma": ma, "mb": mb})
    valid = [s for s in series if s["gap"] is not None]
    if not valid:
        res["reason"] = "segmentation failed"
        return res
    at = min(valid, key=lambda s: abs(s["i"] - (onset if onset is not None else t_c)))
    res["gap_at_onset"] = round(at["gap"], 3)
    res["penetration"] = round(max(s["pen"] for s in valid), 3)
    touch = [s for s in valid if s["gap"] <= GAP_OK]
    flips = sum(1 for a, b in zip(valid, valid[1:]) if (a["gap"] <= GAP_OK) != (b["gap"] <= GAP_OK))
    res["stability_std"] = round(float(np.std([s["gap"] for s in touch])) if len(touch) > 2 else 0.0, 3)
    res["touch_flips"] = flips
    contact = min(valid, key=lambda s: s["gap"])
    if contact["pt"] is not None:
        bB = boxB[contact["i"]]
        res["contact_height"] = round((bB[3] - contact["pt"][1]) / max(1.0, bB[3] - bB[1]), 2)
    res["pass"] = {"gap": res["gap_at_onset"] <= GAP_OK, "penetration": res["penetration"] <= PEN_OK,
                   "stability": res["stability_std"] <= STAB_OK and flips <= 2}
    if physics_b == "single_topple" and "contact_height" in res:
        res["pass"]["location"] = res["contact_height"] >= 0.45  # a block tips when pushed at or above its middle
    # overlay at onset
    f = frames[at["i"]].copy()
    for m, col in ((at["ma"], (0, 200, 255)), (at["mb"], (255, 120, 0))):
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(f, cnts, -1, col, 2)
    for b, col in ((boxA[at["i"]], (0, 200, 255)), (boxB[at["i"]], (255, 120, 0))):
        cv2.rectangle(f, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 1)
    if contact["pt"] is not None:
        cv2.circle(f, contact["pt"], 6, (0, 0, 255), 2)
    cv2.putText(f, f"gap {res['gap_at_onset']:.3f}  pen {res['penetration']:.3f}  t={at['i'] / fps:.2f}s", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    res["_overlay"] = f
    # crop centred on the contact point, about twice the objects' size, for the VLM
    if contact["pt"] is not None:
        half = int(max(boxA[t_c][2] - boxA[t_c][0], boxA[t_c][3] - boxA[t_c][1],
                       boxB[t_c][2] - boxB[t_c][0], boxB[t_c][3] - boxB[t_c][1]))
        cx, cy = contact["pt"]
        H, Wd = frames[0].shape[:2]
        res["_crop"] = (max(0, cx - half), max(0, cy - half), min(Wd, cx + half), min(H, cy + half))
        res["_tc"] = t_c
        ctx = frames[t_c].copy()
        for b, lab, col in ((boxA[t_c], "A", (0, 200, 255)), (boxB[t_c], "B", (255, 120, 0))):
            cv2.rectangle(ctx, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
            cv2.putText(ctx, lab, (int(b[0]), max(18, int(b[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        res["_context"] = ctx
        return res
    ux0 = int(min(boxA[t_c][0], boxB[t_c][0])); uy0 = int(min(boxA[t_c][1], boxB[t_c][1]))
    ux1 = int(max(boxA[t_c][2], boxB[t_c][2])); uy1 = int(max(boxA[t_c][3], boxB[t_c][3]))
    padx, pady = int(0.25 * (ux1 - ux0)) + 10, int(0.25 * (uy1 - uy0)) + 10
    H, Wd = frames[0].shape[:2]
    res["_crop"] = (max(0, ux0 - padx), max(0, uy0 - pady), min(Wd, ux1 + padx), min(H, uy1 + pady))
    res["_tc"] = t_c
    return res


VLM_Q = """The first image shows the whole scene with {A} boxed as A and {B} boxed as B. The other images are enlarged
crops around the moment A reaches B, in time order, each stamped with its time.
Answer from what you see. Return JSON with one field per question, each value one of its option ids:
- location: where {A} touches {B}, compared with how {B} then moves (for example a block tips only when pushed at or
  above its middle). Options: {location}
- gap: when {B} starts to move, the space between {A} and {B}. Options: {gap}
- penetration: whether any part of one object goes inside the other during the contact. Options: {penetration}
- stability: while they are in contact. Options: {stability}"""
VLM_OPTS = {
    "location": ["plausible", "implausible", "cannot_tell"],
    "gap": ["touching", "gap", "cannot_tell"],
    "penetration": ["none", "penetrates", "cannot_tell"],
    "stability": ["stable", "brief", "jitter", "slides_apart", "sinks", "cannot_tell"],
}
VLM_OK = {"location": ("plausible",), "gap": ("touching",), "penetration": ("none",), "stability": ("stable", "brief")}
ITEMS = ("location", "gap", "penetration", "stability")


def save_crops(frames, fps, res, d):
    """A context frame with A and B boxed, then enlarged crops around the contact point for every frame from
    0.3 s before to 0.6 s after the contact, as contact sheets of 6."""
    import judge as J
    x0, y0, x1, y1 = res["_crop"]
    lo, hi = max(0, res["_tc"] - int(0.3 * fps)), min(len(frames) - 1, res["_tc"] + int(0.6 * fps))
    crops = []
    for i in range(lo, hi + 1):
        c = frames[i][y0:y1, x0:x1]
        if c.size == 0:
            continue
        c = cv2.resize(c, (512, max(1, int(c.shape[0] * 512 / max(1, c.shape[1])))), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(c, (0, 0), (120, 26), (0, 0, 0), -1)
        cv2.putText(c, f"t={i / fps:.2f}s", (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        crops.append((i / fps, c))
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    if "_context" in res:
        p = d / "context.jpg"
        ctx = res["_context"]
        cv2.imwrite(str(p), cv2.resize(ctx, (768, int(ctx.shape[0] * 768 / ctx.shape[1]))))
        paths.append(str(p))
    step = max(1, len(crops) // 12)  # at most 12 crops, two sheets of 6
    for k, sh in enumerate(J.contact_sheets(crops[::step], per_sheet=6, cols=3) if crops else []):
        p = d / f"sheet{k}.jpg"
        cv2.imwrite(str(p), sh)
        paths.append(str(p))
    return paths


def ask_vlm(rec_edge, A, B, phrasings=2, samples=2):
    """Majority over 2 phrasings (option orders shuffled) x 2 samples; ties and cannot_tell stay cannot_tell."""
    import random
    import judge as J
    judge = J.CodexJudge()
    votes = {k: [] for k in ITEMS}
    for ph in range(phrasings):
        opts = {}
        for k, o in VLM_OPTS.items():
            body = [x for x in o if x != "cannot_tell"]
            random.Random(f"{rec_edge['key']}-{k}-{ph}").shuffle(body)
            opts[k] = ", ".join(body + ["cannot_tell"])
        q = VLM_Q.format(A=A, B=B, **opts)
        if ph == 1:
            q = q.replace("Answer from what you see.", "Look closely at the contact itself and answer only from the images.")
        for _ in range(samples):
            r = judge.backend.run(q, images=[Path(p) for p in rec_edge["crops"]],
                                  schema={"type": "object", "properties": {k: {"type": "string"} for k in ITEMS}, "required": list(ITEMS)})
            data = r.data if isinstance(r.data, dict) else {}
            for k in ITEMS:
                if data.get(k) in VLM_OPTS[k]:
                    votes[k].append(data[k])
    out = {}
    for k, v in votes.items():
        if not v:
            out[k] = "cannot_tell"
            continue
        top = max(set(v), key=v.count)
        out[k] = top if v.count(top) * 2 > len(v) else "cannot_tell"
    out["_votes"] = votes
    return out


def reliable(geo):
    """Geometry we trust on its own: both objects found, the boxes met, and B's onset was detected."""
    return bool(geo.get("found") and geo.get("contact_by_boxes") and geo.get("t_onset") is not None)


def combine(geo, vlm):
    """Option C with a fallback: geometry and VLM must agree, and a disagreement is unscoreable and listed for
    human review. When the VLM cannot tell and the geometry is reliable, the geometry decides (geometry_only);
    when the geometry cannot measure an item, the VLM decides (vlm_only)."""
    items = {}
    for k in ITEMS:
        g = (geo.get("pass") or {}).get(k) if geo.get("found") else None
        v = (vlm or {}).get(k)
        vp = None if v in (None, "cannot_tell") else v in VLM_OK[k]
        if g is None and vp is None:
            items[k] = {"verdict": "unscoreable", "source": "none"}
        elif g is None:
            items[k] = {"verdict": "pass" if vp else "fail", "source": "vlm_only"}
        elif vp is None:
            items[k] = ({"verdict": "pass" if g else "fail", "source": "geometry_only"} if reliable(geo)
                        else {"verdict": "unscoreable", "source": "geometry_unreliable", "review": True})
        elif g == vp:
            items[k] = {"verdict": "pass" if g else "fail", "source": "agree"}
        else:
            items[k] = {"verdict": "unscoreable", "source": "disagree", "review": True}
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("geom", help="geometry + crops (GPU node)")
    g.add_argument("--tasks", required=True); g.add_argument("--video", required=True, nargs="+"); g.add_argument("--out", required=True)
    g.add_argument("--arm", default=None, help="arm label (default: the video's grandparent directory name)")
    g.add_argument("--shard", type=int, default=0); g.add_argument("--nshard", type=int, default=1)
    g.add_argument("--reverse", action="store_true", help="process the list from the end (to meet a slow run halfway)")
    g.add_argument("--tag", default="", help="suffix for this run's output file")
    v = sub.add_parser("vlm", help="VLM on the saved crops (login node, GPT-5.6)")
    v.add_argument("--out", required=True); v.add_argument("--tasks", required=True); v.add_argument("--workers", type=int, default=4)
    v.add_argument("--samples", type=int, default=2, help="samples per phrasing")
    c = sub.add_parser("score", help="combine geometry and VLM into contact scores")
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "geom":
        tasks = {t["task_id"]: t for t in (json.loads(l) for l in Path(a.tasks).read_text().splitlines() if l.strip())}
        det = Detector()
        depth = Depth(det.dev)
        out.mkdir(parents=True, exist_ok=True)
        done = set()
        gf = out / ("contact_geom.jsonl" if a.nshard == 1 and not a.tag else f"contact_geom.{a.tag}{a.shard}.jsonl")
        for f in out.glob("contact_geom*.jsonl"):
            done |= {(json.loads(l)["arm"], json.loads(l)["video"]) for l in f.read_text().splitlines() if l.strip()}
        vids = list(enumerate(a.video))
        for n_v, vpath in (reversed(vids) if a.reverse else vids):
            if n_v % a.nshard != a.shard:
                continue
            seen = set()  # re-read so two runs meeting halfway skip each other's finished videos
            for f in out.glob("contact_geom*.jsonl"):
                seen |= {(json.loads(l)["arm"], json.loads(l)["video"]) for l in f.read_text().splitlines() if l.strip()}
            done |= seen
            vp = Path(vpath)
            arm = a.arm or vp.parent.parent.name
            if (arm, vp.name) in done:
                continue
            task = tasks[vp.stem.split("__")[0]]
            ev = {e["id"]: e for e in task["events"]}
            frames, fps = read_frames(vp)
            rec = {"arm": arm, "video": vp.name, "task_id": task["task_id"], "edges": {}}
            for ed in task["edges"]:
                if ed["handoff"] != "contact":
                    continue
                A = ev[ed["from"]]["subject"].removeprefix("the ")
                B = ev[ed["to"]]["subject"].removeprefix("the ")
                key = f"{arm}__{vp.stem}__{ed['from']}_{ed['to']}"
                try:
                    res = eval_edge(frames, fps, det, A, B, ev[ed["to"]]["physics"], depth)
                except Exception as e:
                    res = {"found": False, "reason": f"{type(e).__name__}: {e}"}
                if "_overlay" in res:
                    cv2.imwrite(str(out / f"{key}.jpg"), cv2.resize(res["_overlay"], (640, int(res["_overlay"].shape[0] * 640 / res["_overlay"].shape[1]))))
                    res["overlay"] = f"{key}.jpg"
                if "_crop" in res:
                    res["crops"] = save_crops(frames, fps, res, out / "crops" / key)
                res.update(key=key, A=A, B=B)
                rec["edges"][f"{ed['from']}_{ed['to']}"] = {k: v for k, v in res.items() if not k.startswith("_")}
            with open(gf, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("GEOM", arm, vp.name, len(rec["edges"]), "contact edges", flush=True)
    elif a.cmd == "vlm":
        from concurrent.futures import ThreadPoolExecutor
        recs = [json.loads(l) for f in sorted(out.glob("contact_geom*.jsonl")) for l in f.read_text().splitlines() if l.strip()]
        vf = out / "contact_vlm.jsonl"
        done = {json.loads(l)["key"] for l in vf.read_text().splitlines()} if vf.exists() else set()
        todo = [e for r in recs for e in r["edges"].values() if e.get("crops") and e["key"] not in done]

        def run(e):
            try:
                ans = ask_vlm(e, e["A"], e["B"], samples=a.samples)
            except Exception as ex:
                print("VLM FAIL", e["key"], type(ex).__name__, flush=True)
                return
            with open(vf, "a") as f:
                f.write(json.dumps({"key": e["key"], "vlm": ans}) + "\n")
            print("VLM", e["key"], {k: ans[k] for k in ITEMS}, flush=True)

        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(run, todo))
    else:
        recs, seen = [], set()
        for f in sorted(out.glob("contact_geom*.jsonl")):
            for l in f.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    if (r["arm"], r["video"]) not in seen:  # two runs may meet halfway on the same video
                        seen.add((r["arm"], r["video"]))
                        recs.append(r)
        vl = {}
        if (out / "contact_vlm.jsonl").exists():
            for l in (out / "contact_vlm.jsonl").read_text().splitlines():
                x = json.loads(l)
                vl[x["key"]] = x["vlm"]
        videos, review = [], []
        for r in recs:
            edges = {}
            for name, e in r["edges"].items():
                items = combine(e, vl.get(e.get("key")))
                edges[name] = {"items": items, "geometry": {k: e.get(k) for k in ("found", "reason", "gap_at_onset", "penetration",
                               "stability_std", "touch_flips", "contact_height", "delay", "t_contact", "t_onset", "pass")},
                               "vlm": {k: v for k, v in (vl.get(e.get("key")) or {}).items() if k != "_votes"}, "overlay": e.get("overlay")}
                for k, it in items.items():
                    if it.get("review"):
                        review.append({"arm": r["arm"], "video": r["video"], "edge": name, "item": k, "source": it["source"],
                                       "geometry": (e.get("pass") or {}).get(k), "vlm": (vl.get(e.get("key")) or {}).get(k)})
            all_items = [it["verdict"] for e in edges.values() for it in e["items"].values()]
            score = sum(v == "pass" for v in all_items) / len(all_items) if all_items else None
            videos.append({"arm": r["arm"], "video": r["video"], "task_id": r["task_id"], "contact_score": score, "edges": edges})
        arms = {}
        for v in videos:
            arms.setdefault(v["arm"], []).append(v)
        summary = {}
        for arm, vs in arms.items():
            sc = [v["contact_score"] for v in vs if v["contact_score"] is not None]
            per = {}
            for k in ITEMS:
                vals = [e["items"][k]["verdict"] for v in vs for e in v["edges"].values()]
                per[k] = {"pass": vals.count("pass"), "fail": vals.count("fail"), "unscoreable": vals.count("unscoreable")}
            summary[arm] = {"videos": len(vs), "contact_score": round(sum(sc) / len(sc), 3) if sc else None, "items": per}
        (out / "contact_scores.json").write_text(json.dumps({"summary": summary, "videos": videos, "review": review}, indent=1))
        print(json.dumps(summary, indent=1))
        print(f"{len(review)} items for human review")


if __name__ == "__main__":
    main()
