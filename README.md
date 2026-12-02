<div align="center">

<img src="assets/img/logo_mark.png" width="82" alt="">

<h1>DominoPlanner</h1>
<h3>Making Physical Dynamics Programmable in Video Generation</h3>

<p>
<a href="https://infaaa.github.io/">Jinfa Huang</a><sup>1,2</sup>, <a href="https://scholar.google.com/citations?user=Hs923REAAAAJ">Yusheng Xie</a><sup>1</sup>, <a href="https://gaoypeng.github.io/">Yipeng Gao</a><sup>3</sup>, <a href="https://scholar.google.com/citations?user=wyi0bX0AAAAJ">Junzhe Sun</a><sup>1</sup>, <a href="https://tyxiong23.github.io/">Tianyi Xiong</a><sup>4</sup>, <a href="https://dawnliu35.github.io/">Chenxi Liu</a><sup>4</sup>,<br>
<a href="https://wangt-cn.github.io/">Tan Wang</a><sup>5</sup>, <a href="https://qzyou.github.io/">Quanzeng You</a><sup>5</sup>, <a href="https://www.crcv.ucf.edu/person/mubarak-shah/">Mubarak Shah</a><sup>5,6</sup>, <a href="https://www.alithabet.com/">Ali Thabet</a><sup>1</sup>, <a href="https://www.cs.rochester.edu/u/jluo/">Jiebo Luo</a><sup>2</sup>
</p>

<p>
<sup>1</sup>Meta Superintelligence Labs · <sup>2</sup>University of Rochester · <sup>3</sup>University of Southern California<br>
<sup>4</sup>University of Maryland, College Park · <sup>5</sup>Meta · <sup>6</sup>University of Central Florida
</p>

<a href="https://arxiv.org/abs/2612.02403"><img src="https://img.shields.io/badge/arXiv-2612.02403-B31B1B" alt="Paper on arXiv"></a>
<a href="https://infaaa.github.io/DominoPlanner/"><img src="https://img.shields.io/badge/Project_page-DominoPlanner-5354BB" alt="Project page"></a>
<a href="https://github.com/inFaaa/DominoPlanner/tree/main/bench"><img src="https://img.shields.io/badge/DominoChainBench-84_tasks-237457" alt="DominoChainBench tasks and evaluation"></a>

</div>

## Release

[DominoChainBench](bench/) is available with all 84 tasks, the video judge, and the scoring scripts.

## Coming soon

- DominoPlanner training code for supervised fine-tuning and reinforcement learning
- PhyHarness code for executing plans and verifying physical events

## Showcase

DominoPlanner computes when objects interact, then uses that plan to guide a video generator. Select a frame to play the corresponding clip.

| Scene | Computed plan | Generated video |
| --- | :---: | :---: |
| Kitchen. A marble topples dominoes. The last domino flips a spoon and sends a sugar cube into a cup. | [![Kitchen simulation](assets/clips/sc3_hx1_draft.jpg)](https://infaaa.github.io/DominoPlanner/assets/clips/sc3_hx1_draft.mp4) | [![Generated kitchen scene](assets/clips/sc3_hx1_final.jpg)](https://infaaa.github.io/DominoPlanner/assets/clips/sc3_hx1_final.mp4) |
| Workbench. Both balls must reach the bucket before a lever lifts the gate and releases the car. | [![Workbench simulation](assets/clips/sc5_hx2_draft.jpg)](https://infaaa.github.io/DominoPlanner/assets/clips/sc5_hx2_draft.mp4) | [![Generated workbench scene](assets/clips/sc5_hx2_final.jpg)](https://infaaa.github.io/DominoPlanner/assets/clips/sc5_hx2_final.mp4) |

[Watch the project film](https://infaaa.github.io/DominoPlanner/#film) · [Explore all video examples](https://infaaa.github.io/DominoPlanner/#showcase)

## DominoChainBench

Can a video model show a marble knocking over a piece of chalk, then keep the chalk upright when putty holds it in place? Each of the 42 prompt pairs changes one physical condition. The benchmark measures whether the expected events occur in order and reports visual realism separately.

On LTX-2.5, DominoPlanner raises the mean causal chain score from 0.09 to 0.33. [Results across video models](https://infaaa.github.io/DominoPlanner/#results)

| Resource | Contents |
| --- | --- |
| [Tasks](bench/dominochainbench/tasks.jsonl) | Prompts, event graphs, and expected outcomes for all 84 tasks |
| [Evaluation guide](bench/README.md) | Video naming, judge setup, and scoring |
| [Task format](docs/adding_a_task.md) | Fields and instructions for adding a new prompt pair |

## Quick start

Install the benchmark and validate the task file.

```sh
git clone https://github.com/inFaaa/DominoPlanner.git
cd DominoPlanner
python -m pip install -e ./bench
dominochainbench check
```

Expected output: `84 tasks, 0 with errors`.

## Citation

```bibtex
@misc{huang2026dominoplanner,
  title         = {DominoPlanner: Making Physical Dynamics Programmable in Video Generation},
  author        = {Jinfa Huang and Yusheng Xie and Yipeng Gao and Junzhe Sun and Tianyi Xiong and Chenxi Liu and Tan Wang and Quanzeng You and Mubarak Shah and Ali Thabet and Jiebo Luo},
  year          = {2026},
  eprint        = {2612.02403},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.02403}
}
```
