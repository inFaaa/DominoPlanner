# Adding a DominoChainBench task

A task is one JSON line in `bench/dominochainbench/tasks.jsonl`. The questions and the metrics are
generated from its graph, so a new task needs no code.

## Fields

| Field | Meaning |
|---|---|
| `task_id` | Unique id, e.g. `se07` (structure prefix + number); its twin adds `t` |
| `structure` | `single_collision`, `serial_chain`, `fork`, `merge`, `cross_material`, `pause_wait`, `combination` |
| `difficulty` | `easy`, `medium`, `hard` |
| `view`, `duration_s` | Fixed camera view and clip length |
| `entities` | Objects with materials (`rigid`, `liquid`, `cloth`, `granular`, ...) |
| `events` | Subject, description, physical type, and whether it starts initially or is triggered |
| `edges` | Causal edges A to B with a handoff type (`contact`, `threshold`, `support`, `medium`) |
| `forks`, `merges` | Fork rules and merge trigger rules (AND, OR, k of n) |
| `lifecycle` | Pauses with their resume conditions |
| `concurrent` | Events that must happen together |
| `forbidden` | Events that must not happen, each gated by the stage it depends on |
| `final` | The final state |
| `twin`, `variant` | Link to the counterfactual twin, and `normal` or `twin` |
| `prompt` | The text given to the video generator |

## Steps

1. Write the normal task and its twin. The twin keeps the same objects and changes exactly one
   condition so that the chain stops at a known point.
2. Validate:

   ```bash
   dominochainbench check --tasks my_tasks.jsonl
   ```

   The checker rejects cycles, missing trigger rules or resume conditions, triggered events without
   a cause, physical types that do not match the material, and twins that change more than one condition.
3. Look at the generated questions:

   ```bash
   python -c "import json,sys; sys.path.insert(0,'bench/dominochainbench'); import questions; \
   t=json.loads(open('my_tasks.jsonl').readline()); [print(q['qid'], q['text_a']) for q in questions.generate(t)]"
   ```
