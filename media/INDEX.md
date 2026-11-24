# Rollout clips

Recorded 2026-11-06 on an RTX PRO 4000 Blackwell pod (LeRobot v0.6.1, torch 2.11.0+cu128).
Settings as `src/run_baseline.sh`: LIBERO-Goal, `n_action_steps=10`, 256px, `--eval.batch_size=10`, `--seed=2000`,
but `--eval.n_episodes=10`, run through `src/ablations/instruction_override.py` to log per-episode steps and the
decoded instruction. Sub-env i gets init state i and env seed 2000+i, i.e. baseline episodes 0-9 of seed 2000.
Batch size confirmed from each run's logged config: `batch_size=10`, async vec env, as in `run_baseline.sh`.
Rule for "how chosen": init 0 by default; LoRA clips take the first success in inits 0-9; base/reference
clips take another init only if init 0's outcome is against the majority of inits 0-9.
LoRA and base use the `--rename_map` from `src/ablations/run_full.sh`; reference uses none.

**success** = the simulated task's goal was met (episode ends there). Episodes cap at 300 steps.
For swap clips, success means the swapped-in goal was met at some step; the episode still ends only on the
simulated task's own goal, so these clips run the full 300 steps.

Base caveat: `lerobot/smolvla_base` has only SO-100 normalization stats (keys `so100*.buffer.action.*`), which
match no LIBERO key, so state and actions pass un-normalized, and LeRobot sets its action output to LIBERO's 7
dims from the env config (`policies/factory.py` L304). This is not necessarily the checkpoint behind the
reported 0% "before fine-tuning" baseline (`results/raw/baseline-base-step1`), whose provenance is not in the repo.

Not the same episodes as `results/raw`: with identical settings, per-episode outcomes on this pod differ from the
old (L4) pod's seed-2000 baseline episodes 0-9 (cause not verified). The clips show each model's behaviour; they
are not replays of logged baseline episodes. Per-task comparison at the end.
On this pod, runs are deterministic: LoRA task 0 (inits 0-9, same settings) run twice gave bit-identical actions
and MuJoCo states at every step, and pixel-identical videos, also identical to the sweep clips for task 0.

| clip | model | task | instruction given | init | env seed | success | steps | frames | how chosen |
|---|---|---|---|---|---|---|---|---|---|
| `before_after/base_task0_init0_fail.mp4` | base | 0 | "open the middle drawer of the cabinet" | 0 | 2000 | fail | 300 | 300 | init 0 (default) |
| `before_after/base_task1_init0_fail.mp4` | base | 1 | "put the bowl on the stove" | 0 | 2000 | fail | 300 | 300 | init 0 (default) |
| `before_after/base_task2_init0_fail.mp4` | base | 2 | "put the wine bottle on top of the cabinet" | 0 | 2000 | fail | 300 | 300 | init 0 (default) |
| `before_after/base_task5_init0_fail.mp4` | base | 5 | "push the plate to the front of the stove" | 0 | 2000 | fail | 300 | 300 | init 0 (default) |
| `before_after/base_task6_init0_fail.mp4` | base | 6 | "put the cream cheese in the bowl" | 0 | 2000 | fail | 300 | 300 | init 0 (default) |
| `before_after/base_task7_init0_fail.mp4` | base | 7 | "turn on the stove" | 0 | 2000 | fail | 300 | 300 | init 0 (default) |
| `before_after/lora40k_task0_init0_success.mp4` | lora40k | 0 | "open the middle drawer of the cabinet" | 0 | 2000 | success | 155 | 155 | init 0 (default; it succeeded) |
| `before_after/lora40k_task1_init0_success.mp4` | lora40k | 1 | "put the bowl on the stove" | 0 | 2000 | success | 96 | 96 | init 0 (default; it succeeded) |
| `before_after/lora40k_task2_init1_success.mp4` | lora40k | 2 | "put the wine bottle on top of the cabinet" | 1 | 2001 | success | 117 | 117 | selected: first LoRA success in inits 0-9 |
| `before_after/lora40k_task5_init6_success.mp4` | lora40k | 5 | "push the plate to the front of the stove" | 6 | 2006 | success | 232 | 232 | selected: first LoRA success in inits 0-9 |
| `before_after/lora40k_task6_init2_success.mp4` | lora40k | 6 | "put the cream cheese in the bowl" | 2 | 2002 | success | 112 | 112 | selected: first LoRA success in inits 0-9 |
| `before_after/lora40k_task7_init0_success.mp4` | lora40k | 7 | "turn on the stove" | 0 | 2000 | success | 101 | 101 | init 0 (default; it succeeded) |
| `before_after/reference_task0_init0_success.mp4` | reference | 0 | "open the middle drawer of the cabinet" | 0 | 2000 | success | 198 | 198 | init 0 (default) |
| `before_after/reference_task1_init0_success.mp4` | reference | 1 | "put the bowl on the stove" | 0 | 2000 | success | 96 | 96 | init 0 (default) |
| `before_after/reference_task2_init0_success.mp4` | reference | 2 | "put the wine bottle on top of the cabinet" | 0 | 2000 | success | 98 | 98 | init 0 (default) |
| `before_after/reference_task5_init1_success.mp4` | reference | 5 | "push the plate to the front of the stove" | 1 | 2001 | success | 111 | 111 | selected: init 0 against the 9/10 majority; first init matching it |
| `before_after/reference_task6_init1_success.mp4` | reference | 6 | "put the cream cheese in the bowl" | 1 | 2001 | success | 91 | 91 | selected: init 0 against the 6/10 majority; first init matching it |
| `before_after/reference_task7_init0_success.mp4` | reference | 7 | "turn on the stove" | 0 | 2000 | success | 78 | 78 | init 0 (default) |
| `swap/reference_task1_init0_swapto7_success.mp4` | reference | 1 | "turn on the stove" | 0 | 2000 | success | 300 | 300 | init 0 (default); task pair 1<->7 selected from old-pod swap logs |
| `swap/reference_task7_init0_swapto1_success.mp4` | reference | 7 | "put the bowl on the stove" | 0 | 2000 | success | 300 | 300 | init 0 (default); task pair 1<->7 selected from old-pod swap logs |

Swap clips (simulated task 1 = put the bowl on the stove, 7 = turn on the stove):

- `swap/reference_task1_init0_swapto7_success.mp4`: swapped-in goal (task 7) first met at step 73; original goal (task 1) not met; swapped-in goal met in 10/10 inits
- `swap/reference_task7_init0_swapto1_success.mp4`: swapped-in goal (task 1) first met at step 96; original goal (task 7) not met; swapped-in goal met in 9/10 inits

Clip choices other than init 0:

- lora40k task 2: init 0 failed; first success in inits 0-9 is init 1.
- lora40k task 5: init 0 failed; first success in inits 0-9 is init 6.
- lora40k task 6: init 0 failed; first success in inits 0-9 is init 2.
- reference task 5: init 0 failed but 9/10 succeeded in inits 0-9; using init 1 as representative.
- reference task 6: init 0 failed but 6/10 succeeded in inits 0-9; using init 1 as representative.

Inits 0-9, seed 2000, this pod vs old pod baseline:

| model | task | this pod | old pod | same outcome per episode |
|---|---|---|---|---|
| base | 0 | 0/10 | 0/10 | 10/10 |
| base | 1 | 0/10 | 0/10 | 10/10 |
| base | 2 | 0/10 | 0/10 | 10/10 |
| base | 5 | 0/10 | 0/10 | 10/10 |
| base | 6 | 0/10 | 0/10 | 10/10 |
| base | 7 | 0/10 | 0/10 | 10/10 |
| lora40k | 0 | 6/10 | 4/10 | 6/10 |
| lora40k | 1 | 9/10 | 6/10 | 7/10 |
| lora40k | 2 | 8/10 | 8/10 | 6/10 |
| lora40k | 5 | 3/10 | 2/10 | 7/10 |
| lora40k | 6 | 2/10 | 3/10 | 7/10 |
| lora40k | 7 | 10/10 | 8/10 | 8/10 |
| reference | 0 | 7/10 | 7/10 | 10/10 |
| reference | 1 | 10/10 | 10/10 | 10/10 |
| reference | 2 | 8/10 | 9/10 | 7/10 |
| reference | 5 | 9/10 | 4/10 | 3/10 |
| reference | 6 | 6/10 | 6/10 | 4/10 |
| reference | 7 | 10/10 | 10/10 | 10/10 |
