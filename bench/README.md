<div align="center">

# DominoChainBench

### Multistage causal chains in generated videos

<img src="../docs/assets/dominochainbench.jpg" width="100%">

</div>

DominoChainBench measures whether a generated video gets **multistage physical causality** right,
and how realistic it looks. The input is text and the output is a video. A VLM judge answers
measurement questions generated from each task graph, and two primary scores are reported side by
side, never combined into one total:

- **Causal chain score (CCS)**: the share of causal units that are verified.
- **Realism level**: a 1 to 5 photorealism grade from still frames.

The benchmark is a separate package with three dependencies (`numpy`, `opencv-python`, `openai`),
so any video model can be evaluated without the rest of this repository.

## Tasks

84 tasks in `dominochainbench/tasks.jsonl`: 7 causal structures with 6 tasks each, and each task
paired with a counterfactual twin that changes exactly one condition so that the chain must stop.

| Structure | Tasks | What it tests |
|---|---|---|
| Single collision | 12 | One contact handoff |
| Serial chain | 12 | A sequence of handoffs in order |
| Fork | 12 | One event triggering several |
| Merge | 12 | AND, OR, and k of n trigger rules |
| Cross material | 12 | Handoffs across rigid, liquid, granular, and cloth |
| Pause and resume | 12 | Stopping and resuming on a condition |
| Combination | 12 | Several of the above in one task |

Each line of the task file is one task graph: entities with materials, events with physical types,
causal edges with handoff types, forks, merges, lifecycle conditions, forbidden events, the final
state, and the prompt given to the generator. The metric definitions are below.

## Install

```bash
pip install -e bench/        # from the repository root
dominochainbench check       # 84 tasks, 0 with errors
```

## One command evaluation

```bash
python bench/run_eval.py --videos my_videos/ --out results/ \
    --judge-url http://127.0.0.1:8000/v1 --judge-model Qwen3.8-27B
```

Add a second `--judge-url` (and `--judge-model`) to follow the paper protocol, where a verdict
counts only when both judges give the same definite answer.

## Adding a task

Write the task graph as one JSON line, run `dominochainbench check` on the file, and the questions
and metrics follow from the graph. See [`docs/adding_a_task.md`](../docs/adding_a_task.md).

## Evaluate a batch of videos

Run the commands in this section and the sections below from the `bench` directory. Set `JUDGE_API_KEY` if your judge endpoint requires a key.

**1. Name the videos** `<task_id>__<anything>.mp4` (e.g. `se04__s0.mp4`), or just `<task_id>.mp4`, and put them in one directory.

**2. Run the judge**: one or two judges, each writing its own file.

```bash
# Qwen3.8-27B (or any OpenAI-compatible endpoint)
python dominochainbench/judge.py --tasks dominochainbench/tasks.jsonl --videos videos/ --out answers.qwen.jsonl \
    --backend openai --base-url http://127.0.0.1:8000/v1 --model Qwen3.8-27B --judge-name qwen38

# a second judge, e.g. GPT-5.6 behind any OpenAI compatible endpoint
python dominochainbench/judge.py --tasks dominochainbench/tasks.jsonl --videos videos/ --out answers.gpt.jsonl \
    --backend openai --base-url $OPENAI_BASE_URL --model gpt-5.6 --judge-name gpt56
```

Defaults: 8 fps, up to 80 frames, two phrasings × 3 samples. Options are shuffled per task, question and phrasing; only ordinal scales such as counts and the 1–5 level keep their order. Re-running skips videos already judged. `--repair` re-asks only the questions a judge dropped: still questions with their still frame, video questions with the video.

**3. Score**: several answer files can belong to the same group (`group=file`).

```bash
python dominochainbench/score.py --tasks dominochainbench/tasks.jsonl \
    --answers mymodel=answers.qwen.jsonl mymodel=answers.gpt.jsonl \
    --out scores.json
# --judges gpt56   uses only one judge
```

`scores.json` holds:

- `summary.<group>`:
  - `causal_score`: mean causal chain score;
  - `realism_score`: realism level mapped to 0–1, i.e. (level − 1) / 4;
  - `motion_score`: motion naturalness;
  - `depth_ratio`: mean chain depth;
  - `strict_success`: strict successes;
  - `units`: verified / broken / unscoreable counts;
  - `defects`: how often each appearance defect occurs;
  - per-layer pass rates.
- `videos[]`, per video:
  - `causal_score`, `chain_depth` / `stages`;
  - status of every edge, forbidden event and lifecycle check, and which part failed;
  - `first_failure`;
  - `realism_level` (1–5, per judge), `defects`, `scene_ok`;
  - every question's answer and verdict.

## Metric definitions (short)

**Causal chain score**

Each causal edge A→B is checked on its own. It is verified only if all five parts pass:

1. A and B both occur: the judge says the event happened, **and** the displacement measurement is "clearly moves";
2. A starts no later than B, computed from the start times the judge reads off the frames (tolerance 0.25 s);
3. the judge names A as the cause of B (multiple choice; the options include distractor objects and "nothing touches it");
4. the handoff delay is within the window: B's start minus the time A reaches B (contact −0.25 to +0.6 s; support removal and medium transfer −0.25 to +1.5 s);
5. for contact handoffs, A and B are touching at the instant B starts.

Other causal units:

- **Merge nodes** are one unit each; their input edges are not scored separately. The node must occur, its cause must be named correctly, and it must fire only once enough inputs have **arrived**. Arrival times are read by the judge for each input: AND needs all, OR one, k-of-n k. "Still valid" visible states are checked too.
- **Twins** must show the trial was executed. A "reach the blocker" unit requires the upstream event, the arrival, and contact at the arrival.
- **Forbidden events** are tested only if the stage they depend on (`gated_by`) actually happened. If that stage fails, the unit is broken; a static video earns nothing.
- **Lifecycle checks** in pause/wait tasks: no creeping forward during the pause, and resume only after the condition. A pause needs a clearly read stop time.

Score = verified units / total units. Under the both-judges rule, a verdict counts only when the two judges give the same definite answer. Unscoreable never counts as a pass.

**Realism level**

Take one still frame at 20%, 50% and 80% of the video. Ask about each frame separately, attaching only that frame, and grade it 1–5:

| Level | Meaning |
|---|---|
| 1 | Obviously CG |
| 2 | A decent 3D render |
| 3 | A high-quality render with CG tells |
| 4 | Looks like a photo with small tells |
| 5 | Indistinguishable from a photo |

Average over frames, phrasings and judges. The defect checklist (plastic surfaces, missing contact shadows, floating objects, repeated textures, warped geometry, fake water or smoke) explains the score.

**Reported separately**: motion naturalness, per-layer physics and control flow, and scene compliance (objects in frame, fixed view). None of these enter the two primary scores.

## Contact evaluation (third axis)

```bash
python dominochainbench/contact_eval.py geom  --tasks dominochainbench/tasks.jsonl --out contact/ --video videos/*.mp4   # GPU: Grounding DINO + Depth Anything
python dominochainbench/contact_eval.py vlm   --tasks dominochainbench/tasks.jsonl --out contact/                        # VLM on the zoomed crops
python dominochainbench/contact_eval.py score --out contact/                                            # -> contact/contact_scores.json
```

Each rigid contact edge is checked on four items: plausible contact location, no gap, no penetration, stable contact. Rules for combining the two sources:

- geometry and VLM must agree;
- a clear disagreement is unscoreable and listed for human review;
- if the VLM cannot tell and the geometry is reliable, the geometry decides;
- an item the geometry cannot measure uses the VLM alone.

Contact quality score = passed items / all items. The geometry stage needs the Grounding DINO and Depth Anything v2 weights; set `WEIGHTS` at the top of `dominochainbench/contact_eval.py`. The optional contact VLM stage requires the GenHarness backend used by the authors. The main benchmark uses the OpenAI-compatible endpoint described above.

## Tamper test

```bash
python dominochainbench/tamper.py --videos videos/ --source mymodel --out tamper_videos/
```

Judge and score the tampered videos the same way. A sound evaluation gives each tampered video a lower causal chain score than its original.
