# Does SmolVLA understand its instructions, or just recognize them? Language ablations on LIBERO-Goal

## Question

SmolVLA takes camera images and a text instruction and outputs arm actions. LIBERO-Plus (arXiv 2510.13626) and LIBERO-PRO both report that VLAs largely ignore language. I wanted to look at a setting where a policy can't ignore it, and ask what it does with the instruction: does it understand the words, or does it treat each sentence it was trained on as a label for one behavior?

LIBERO-Goal is that setting. All 10 Goal tasks start from the same scene: same objects, same fixtures, same initial predicates (`results/goal_suite_check/report.json`). Only the goal differs, so the scene alone can't tell the model which task to do, and any policy that succeeds has to get the task from the instruction. The experiments then test how it does that. Swapping in another task's instruction checks that the instruction picks the task. Removing the instruction shows what the policy does by default. Rewording an instruction, or combining familiar words in a new way, checks whether it understands the words or only recognizes the exact training sentences. For "turn on the stove" (the one task file I read), the 50 starting states vary the arm's joint angles by up to about 0.11 rad and shift four objects (bowl, cream cheese, wine bottle, plate) by a few centimetres.

## Models

| model | what it is | trained weights |
|---|---|---|
| base | `lerobot/smolvla_base`, never trained on LIBERO | none |
| LoRA (mine) | base + LoRA (r=16, PEFT defaults), all 10 Goal tasks, 428 demos from `lerobot/libero`, batch 64, 40k steps | 742,656 added weights on the action expert's attention (q, v) and on the state, action and time projections; vision and language model frozen |
| reference | `HuggingFaceVLA/smolvla_libero`, fine-tuned on LIBERO by Hugging Face | its config says `train_expert_only: true`, `freeze_vision_encoder: true`. Its full training config isn't published, so I can't confirm more |

Step 40000 was fixed as the final LoRA checkpoint before evaluation. The adapter is in `checkpoints/lora-goal10-40k-step40000/`.

## Evaluation setup

A **task** is the scene the simulator sets up and the goal it checks. I used six Goal tasks: 0 (open the middle drawer), 1 (bowl on stove), 2 (wine bottle on cabinet), 5 (push plate to front of stove), 6 (cream cheese in bowl), 7 (turn on stove).

A **condition** is the instruction the model receives in that scene. There are four main ones: the real instruction (baseline), another task's instruction (swapped), no instruction (newline-only), and a reworded instruction (rephrased).

Each condition is run the same way for each model:

| | count |
|---|---|
| starting states per task | 50 |
| seeds (2000, 3000, 4000) | × 3 |
| episodes per task | = 150 |
| tasks | × 6 |
| **episodes per model per condition** | **= 900** |

All three seeds use the same 50 starting states; the seed changes the randomness during the episode, so the same start can succeed under one seed and fail under another. Two runs are smaller: the control (real instruction, 1 seed, so 6 × 50 = 300 episodes per model) and the composition test (1 task, 3 new instructions × 150 = 450 episodes, reference only). The base model ran only the baseline.

Settings for every run: `n_action_steps=10`, 256 px images, episodes cap at 300 steps. Success means the simulator's goal check was true at some step. Spread (±) is the standard deviation of the three per-seed success rates.

Instructions were replaced with `src/ablations/instruction_override.py`, which also decodes the tokens the policy received (`instructions_seen.json` per run), so a broken override can't pass for a policy ignoring language.

## Baselines

Each model ran on the six tasks with their real instructions. Base is SmolVLA before any LIBERO training. LoRA is my fine-tune. The reference is `HuggingFaceVLA/smolvla_libero`, a SmolVLA that Hugging Face fine-tuned on LIBERO and published; I didn't train it. I use it as a stronger comparison, and as a check that effects showing up in both fine-tuned models aren't specific to my checkpoint.

| | base | LoRA | reference |
|---|---|---|---|
| success | 0/900 | 450/900 = 50.0% (±0.9) | 703/900 = 78.1% (±2.8) |

The base row is a sanity floor, not a measurement of what SmolVLA knows. It's `smolvla_base` after one training step on `lerobot/libero` (batch 4), which attached LIBERO's normalization stats. Without that, the base model has only SO-100 stats and its actions aren't normalized for LIBERO at all.

## Experiment 1: swapped instruction

The simulator sets up one task, but the model gets a different task's instruction. For example, the simulator runs task 1, "put the bowl on the stove", and the model is told "turn on the stove" (task 7's instruction). At every step the simulator checks two goals:

- the original goal (task 1): is the bowl on the stove?
- the swapped-in goal (task 7): is the stove on?

The episode would end early if the original goal were met; otherwise it runs the full 300 steps. In this pair, the reference turned the stove on in 148 of 150 episodes and put the bowl on the stove in 0. LoRA turned the stove on in 136 and put the bowl on the stove in 0. `media/swap/reference_task1_init0_swapto7_success.mp4` shows one of these episodes.

All six tasks were swapped in pairs the same way: 0↔2, 1↔7, 5↔6. Results across all six:

| | LoRA | reference |
|---|---|---|
| original task done | 0/900 | 0/900 |
| swapped-in task done | 436/900 = 48.4% (±3.2) | 743/900 = 82.6% (±1.8) |
| swapped-in task's own baseline | 450/900 | 703/900 |
| control: partner goal met by accident with the real instruction | 0/300 | 0/300 |

A model that ignored language would keep doing what the scene suggests. Both models did what they were told instead, about as often as on that task's own baseline. The model does pay attention to language. That makes sense here, because the tasks start from nearly identical states, so the language is required for the baselines to achieve anything.

This only shows that a *familiar* instruction picks the task. Every swapped-in instruction is one of the 10 training sentences word for word, so the model could be treating each sentence as a label for a behavior without understanding the words.

## Experiment 2: no instruction

The instruction was replaced with `""`, which the tokenizer turns into a single newline. LoRA completed 0/900 tasks and the reference 3/900, all three in the "turn on the stove" scene. The reference also turned the stove on 5 times in the "bowl on the stove" scene, where that wasn't the goal. Without an instruction, neither model does any task reliably. The reference shows a slight default toward the stove (8 of 900 episodes), nothing more.

## Experiment 3a: reworded instruction

Each instruction got one rewording with the same meaning (`configs/instructions/rephrased.json`).

| task | original → reworded | LoRA | reference |
|---|---|---|---|
| 0 | open the middle drawer of the cabinet → pull out the middle drawer of the cabinet | 32 → 0 | 86 → 73 |
| 1 | put the bowl on the stove → set the bowl down on the stove | 110 → 44 | 134 → 125 |
| 2 | put the wine bottle on top of the cabinet → place the wine bottle on the top of the cabinet | 111 → 16 | 124 → 23 |
| 5 | push the plate to the front of the stove → slide the plate in front of the stove | 44 → 0 | 111 → 0 |
| 6 | put the cream cheese in the bowl → place the cream cheese inside the bowl | 23 → 0 | 100 → 39 |
| 7 | turn on the stove → switch the stove on | 130 → 89 | 148 → 56 |
| all | | 50.0% → 16.6% (±3.6) | 78.1% → 35.1% (±2.3) |

(Counts out of 150 per task.)

I'd call this overfitting to the exact wording: performance on the trained phrase is much better than on a phrase the model never saw. It isn't total, though. If the models had only memorized the exact strings, a rewording would act like the empty instruction and score near 0. In the videos, the reworded instruction is usually understood and attempted, but not completed. On the plate task the plate gets caught on the cabinet (`media/to_watch/1_rephrased_plate_failed_start0.mp4`). On the stove task the reference's gripper keeps nearly missing the knob, and its successful reworded runs take a median of 124 steps against 71 with the original wording (the original-wording figure is from the control run, seed 2000 only). LoRA doesn't show this slowdown: 82 steps reworded vs 87 original.

The per-task numbers can't be read as task effects. Each task got one rewording, so a single phrase and its task are confounded. The plate task dropped to 0/300 across both models with "slide the plate in front of the stove", and I can't tell whether another wording would have worked.

## Experiment 3b: composition

In training, cream cheese only appears in "put the cream cheese in the bowl". I gave the reference model three new combinations in that task's scene, 150 episodes each: cream cheese on the plate, on the stove, and on top of the cabinet. I wrote LIBERO-style goal checks for each (for example `(On cream_cheese_1 plate_1)`) and verified them: false in all 50 starting states, true after placing the cheese on the target in the simulator (`results/composition/goal_check.json`).

| instruction | requested goal met | cream cheese lifted | bowl lifted | gripper's closest destination (median distance) |
|---|---|---|---|---|
| cream cheese on the plate | 1/150 | 21 | 15 | plate (0.08 m) |
| cream cheese on the stove | 1/150 | 53 | 12 | stove (0.11 m) |
| cream cheese on top of the cabinet | 0/150 | 0 | 80 | cabinet top (0.11 m) |

"Lifted" means the object rose more than 5 cm. The model reached the requested goal 2 times out of 450. In every case the gripper got closest to the destination named in the instruction, so it understood where to go. Which object it picked up is less consistent. For the cabinet it never lifted the cream cheese and went for the bowl in about half the episodes (and put the bowl on the cabinet 16 times). "Put the bowl on top of the cabinet" is a training task, so the bowl is the object it learned to put there. But "on the plate" and "on the stove" were also only paired with the bowl in training (tasks 8 and 1), and there it lifted the cream cheese more often than the bowl. The pull toward the trained object is strong for one destination and weak for the other two.

## What I'd conclude

On LIBERO-Goal, both models use the instruction: it decides which task they attempt (0/900 original goals under a swap), and without it they do almost nothing. But they lean heavily on the exact trained sentences. One mild rewording cuts success by more than half, and new combinations of familiar words almost never succeed. The destination word steers the arm, while the object word is sometimes overridden by the object that went with that destination in training.

This differs from LIBERO-Plus and LIBERO-PRO mostly because of the suite. In Goal, language is the only way to tell tasks apart, so a policy that succeeds at all has to use it. I haven't tested whether the same models ignore language on suites where the scene gives the task away.

## Limits

- One rewording per task, and the composition test covers one object (cream cheese) on the reference model only.
- Same seed, different hardware, different episodes. Re-recording the clips on a different GPU gave per-episode outcomes that differed from the original runs (reference task 5, starts 0–9: 9/10 vs 4/10; `media/INDEX.md`). Seeds fix the starting states, not the outcomes across machines.
- "Task done" means the goal check was true at any step, the same rule LIBERO uses to end an episode.
- The LoRA model is weaker than the reference (50.0% vs 78.1%), but both show the same pattern in every ablation, so the pattern isn't a quirk of one checkpoint.
- The adapter's config doesn't pin a revision of `lerobot/smolvla_base`, so loading it later could pick up a changed base model.

## Next step

More rewordings per task (say 5), on both models. That would separate the effect of the wording from the effect of the task, which the current numbers can't do.
