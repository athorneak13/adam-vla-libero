# adam-vla-libero

I fine-tuned SmolVLA (`lerobot/smolvla_base`, ~450M params) with LoRA on the 10 LIBERO-Goal tasks, then tested whether the policy understands its instructions or only recognizes the exact sentences it was trained on. I ran the same tests on Hugging Face's published LIBERO fine-tune (`HuggingFaceVLA/smolvla_libero`) for comparison.

**Scope:** one suite (LIBERO-Goal), six evaluated tasks, LoRA on a 450M-parameter model. This is a demonstration of driving the stack end to end, not a foundation-model result.

**The write-up is [docs/analysis.md](docs/analysis.md).** Short answer: mostly recognition, with some understanding.

![Base, LoRA and reference on "put the bowl on the stove"](media/gifs/before_after_task1.gif)

*"Put the bowl on the stove", same starting state. Left to right: base model before fine-tuning (fails), my LoRA model, the reference model.*

![Reference model given swapped instructions](media/gifs/swap_reference_1_7.gif)

*Swapped instructions, reference model. Left: the scene is set up for "put the bowl on the stove", but the model is told "turn on the stove", and it turns the stove on. Right: the reverse.*

## Results

Every number below: six LIBERO-Goal tasks × 50 starting states × 3 seeds (2000, 3000, 4000) = 900 episodes per model, `n_action_steps=10`. Spread (±) is the standard deviation across the three seeds.

### Before vs after fine-tuning, per task

Real instructions, 150 episodes per task.

| task | instruction | base, before fine-tuning* | LoRA (mine) | reference |
|---|---|---|---|---|
| 0 | open the middle drawer of the cabinet | 0.0% | 21.3% ±10.3 | 57.3% ±4.6 |
| 1 | put the bowl on the stove | 0.0% | 73.3% ±2.3 | 89.3% ±2.3 |
| 2 | put the wine bottle on top of the cabinet | 0.0% | 74.0% ±6.9 | 82.7% ±6.4 |
| 5 | push the plate to the front of the stove | 0.0% | 29.3% ±3.1 | 74.0% ±10.0 |
| 6 | put the cream cheese in the bowl | 0.0% | 15.3% ±5.0 | 66.7% ±1.2 |
| 7 | turn on the stove | 0.0% | 86.7% ±3.1 | 98.7% ±1.2 |
| all | | 0/900 | 50.0% ±0.9 | 78.1% ±2.8 |

\*`lerobot/smolvla_base` after one training step on LIBERO data, which attaches LIBERO's normalization stats. Without that step the base model's actions aren't scaled for this robot at all, so treat this column as a floor, not a measure of what SmolVLA knows.

### Language ablations

| instruction given | LoRA (mine) | reference |
|---|---|---|
| real instruction (baseline) | 50.0% ±0.9 | 78.1% ±2.8 |
| another task's instruction: original task done | 0/900 | 0/900 |
| another task's instruction: swapped-in task done | 48.4% ±3.2 | 82.6% ±1.8 |
| empty instruction | 0/900 | 3/900 |
| reworded instruction (one rewording per task) | 16.6% ±3.6 | 35.1% ±2.3 |
| new combination: "put the cream cheese on the plate / stove / top of the cabinet" | not run | 2/450 |

The composition row is one scene (task 6) with three new instructions × 150 episodes, reference only. [docs/analysis.md](docs/analysis.md) has per-task tables for each experiment.

## Videos

All clips are in [media/](media/), and [media/INDEX.md](media/INDEX.md) lists each clip's model, task, starting state, outcome and why it was chosen.

- [media/before_after/](media/before_after/): base, LoRA and reference on each of the six tasks.
- [media/swap/](media/swap/): the two swap clips in the GIF above.
- [media/to_watch/](media/to_watch/): reworded and composition examples.

The clips were recorded on a different GPU from the reported runs. With the same seed, single episodes can come out differently across machines, so the clips show typical behavior and aren't replays of logged episodes. The GIFs play at about real time; the `.mp4` files play about 4× fast.

## Running it

Everything runs on a Linux GPU pod with the repo at `/workspace/adam-vla-libero`. LeRobot is pinned to tag `v0.6.1` (`7e241bd`).

Set up once:

```bash
bash setup/install.sh
source setup/env.sh
```

Fine-tune (the reported model is 40000 steps). It logs to Weights & Biases, so run `wandb login` first, or turn logging off:

```bash
src/run_lora.sh 40000 /workspace/outputs/lora
src/run_lora.sh 40000 /workspace/outputs/lora --wandb.enable=false   # without W&B
```

Evaluate with the reported settings (`lora`, `reference` or `base`):

```bash
src/evaluate.sh lora /workspace/outputs/eval-lora
```

Any extra arguments go straight to `lerobot-eval` and override the defaults. A quick check, 2 episodes per seed on one task:

```bash
src/evaluate.sh lora /workspace/outputs/smoke "--env.task_ids=[7]" --eval.n_episodes=2 --eval.batch_size=2
```

On RunPod, `/workspace` is a network filesystem, so the first Python start of each run can take several minutes while it reads the venv.

Run the language ablations on both models:

```bash
src/ablations/run_full.sh
```

The LoRA adapter in `checkpoints/` loads on top of `lerobot/smolvla_base`. Its config doesn't pin a base-model revision, so a later change to that Hub repo would change what it loads onto.

## Repo layout

```
setup/                                   install.sh (one-time) and env.sh (source before every run)
checkpoints/lora-goal10-40k-step40000/   LoRA adapter (742,656 params) + configs + normalization stats
configs/                                 episode lists and instruction overrides per experiment
src/run_lora.sh                          fine-tune (wraps lerobot-train)
src/evaluate.sh, src/run_baseline.sh     evaluate (wraps lerobot-eval)
src/ablations/instruction_override.py    lerobot-eval with the instruction replaced; logs both goals per step
src/ablations/run_full.sh                swapped / empty / reworded / control batch
src/ablations/run_composition.sh         composition batch
src/check_goal_suite.py                  checks that all Goal tasks share one scene
results/                                 summaries; results/raw/ has every per-episode log
media/                                   rollout clips and GIFs
docs/analysis.md                         the write-up
```

## License

MIT, see [LICENSE](LICENSE).
