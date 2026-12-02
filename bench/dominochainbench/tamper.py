"""Known-bad variants of real videos, for checking that the evaluation can
tell (spec 6.2). Each variant breaks causality in a way a correct score must
punish:
  reverse   play backwards: effects come before causes
  freeze    hold the middle frame for the second half: later events never happen
  shuffle   cut into 4 chunks and play them 3,1,4,2: order and timing scrambled
Output names keep the task id first: <task>__<source>_<variant>.mp4

  python tamper.py --videos DIR --source code --out OUTDIR
"""
import argparse
from pathlib import Path

import cv2


def read(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, fps


def write(path, frames, fps):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


VARIANTS = {
    "reverse": lambda fr: fr[::-1],
    "freeze": lambda fr: fr[:len(fr) // 2] + [fr[len(fr) // 2]] * (len(fr) - len(fr) // 2),
    "shuffle": lambda fr: [f for i in (2, 0, 3, 1) for f in fr[i * len(fr) // 4:(i + 1) * len(fr) // 4]],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", type=Path, required=True)
    ap.add_argument("--source", required=True, help="label of the source arm, used in output names")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for v in sorted(args.videos.glob("*.mp4")):
        frames, fps = read(v)
        task = v.stem.split("__")[0]
        for name in args.variants:
            dst = args.out / f"{task}__{args.source}_{name}.mp4"
            write(dst, VARIANTS[name](frames), fps)
            print("wrote", dst)


if __name__ == "__main__":
    main()
