"""Run lerobot-eval with the instruction replaced, leaving the simulated task and its goal unchanged.

Usage: instruction_override.py --instructions=<file.json> <normal lerobot-eval args>

The JSON file looks like {"condition": "swap", "instructions": {"1": "turn on the stove"}}, keyed by
task id. Tasks not listed keep their real instruction.

Writes <output_dir>/instructions_seen.json: for each task, the text decoded from the tokens the policy
actually received. Check this file, since a failed override would look like a policy ignoring language.

An optional "score_goals" entry, such as {"1": [1, 7]}, also records whether each listed task's goal was
met at any step while simulating task 1, in <output_dir>/goal_scores/. Episodes still end only on the
simulated task's own goal. This needs parallel envs (--eval.batch_size above 1).

An optional "extra_goals" entry, such as {"6": {"cheese_on_plate": [["on", "cream_cheese_1", "plate_1"]]}},
records goals no suite task defines, under the given names. Tasks using it also need a "score_goals" entry.

An optional "track_targets" entry, such as {"6": ["plate_1", "flat_stove_1_cook_region"]}, also logs per episode
each scene object's largest displacement and lift from its start position, its final position, and the gripper's
closest approach to each listed target. Tasks using it also need a "score_goals" entry.

All setup lives in main(): forkserver env workers re-import this file, and must not run it.
"""

import atexit
import json
import sys
from functools import partial
from pathlib import Path

import lerobot.scripts.lerobot_eval as ev
from transformers import AutoTokenizer

TOKENS_KEY = "observation.language.tokens"
MASK_KEY = "observation.language.attention_mask"


def read_arg(name: str, remove: bool = False) -> str:
    prefix = f"--{name}="
    for arg in sys.argv[1:]:
        if arg.startswith(prefix):
            if remove:
                sys.argv.remove(arg)
            return arg[len(prefix) :]
    raise SystemExit(f"missing required argument {prefix}<value>")


def make_scored_env(
    make_env, suite_name: str, score_tasks: list[int], extra_goals: dict, track_targets: list[str], out_dir: str
):
    """Build a sub-env inside its worker process, logging one JSON line per episode."""
    import json as json_module

    import numpy as np
    from pathlib import Path as PathClass

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    env = make_env()
    suite = benchmark.get_benchmark_dict()[suite_name]()
    goals = {}
    for task_id in score_tasks:
        task = suite.get_task(task_id)
        path = PathClass(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        goals[task_id] = robosuite_parse_problem(str(path))["goal_state"]
    goals.update(extra_goals)

    log = PathClass(out_dir) / f"task{env.task_id}_env{env.episode_index}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    real_reset, real_step, real_close = env.reset, env.step, env.close
    state = {"episode": None}

    def flush():
        if state["episode"] is not None:
            with log.open("a") as f:
                f.write(json_module.dumps(state["episode"]) + "\n")
            state["episode"] = None

    def reset(seed=None, **kwargs):
        flush()
        init_state = env.init_state_id
        result = real_reset(seed=seed, **kwargs)
        state["episode"] = {
            "sim_task": env.task_id,
            "init_state": init_state % 50,
            "seed": seed,
            "steps": 0,
            "sim_success": False,
            "first_step_met": {str(t): None for t in goals},
            "met_at_end": {str(t): False for t in goals},
        }
        if track_targets:
            problem = env._env.env
            state["start"] = {name: object_position(problem, name) for name in problem.objects_dict}
            state["episode"].update(
                max_displacement={name: 0.0 for name in problem.objects_dict},
                max_lift={name: 0.0 for name in problem.objects_dict},
                final_position={},
                min_gripper_distance={name: None for name in track_targets},
            )
        return result

    def step(action):
        result = real_step(action)
        episode = state["episode"]
        problem = env._env.env
        episode["steps"] += 1
        for task_id, goal in goals.items():
            met = all(problem._eval_predicate(predicate) for predicate in goal)
            episode["met_at_end"][str(task_id)] = bool(met)
            if met and episode["first_step_met"][str(task_id)] is None:
                episode["first_step_met"][str(task_id)] = episode["steps"]
        episode["sim_success"] = bool(result[4].get("is_success", False))
        if track_targets:
            track(problem, episode)
        return result

    def object_position(problem, name: str) -> np.ndarray:
        if name in problem.objects_dict:
            return np.array(problem.sim.data.body_xpos[problem.obj_body_id[name]])
        return np.array(problem.object_states_dict[name].get_geom_state()["pos"])

    def track(problem, episode: dict) -> None:
        # Distances in metres. Gripper distance is to the target's centre, so it never reaches 0 for large targets.
        for name, start in state["start"].items():
            now = object_position(problem, name)
            episode["max_displacement"][name] = max(episode["max_displacement"][name], float(np.linalg.norm(now - start)))
            episode["max_lift"][name] = max(episode["max_lift"][name], float(now[2] - start[2]))
            episode["final_position"][name] = [round(float(x), 4) for x in now]
        gripper = np.array(problem.sim.data.site_xpos[problem.robots[0].eef_site_id])
        for name in track_targets:
            distance = float(np.linalg.norm(gripper - object_position(problem, name)))
            best = episode["min_gripper_distance"][name]
            episode["min_gripper_distance"][name] = distance if best is None else min(best, distance)

    def close():
        flush()
        return real_close()

    env.reset, env.step, env.close = reset, step, close
    return env


class RecordingPreprocessor:
    """Decode what the tokenizer produced, once per distinct token sequence."""

    def __init__(self, preprocessor, tokenizer, current_task: dict, seen: dict):
        self._preprocessor = preprocessor
        self._tokenizer = tokenizer
        self._current_task = current_task
        self._seen = seen
        self._seen_tokens: set[tuple[int | None, tuple[int, ...]]] = set()

    def __getattr__(self, name):
        return getattr(self._preprocessor, name)

    def __call__(self, observation):
        output = self._preprocessor(observation)
        task_id = self._current_task["id"]
        for tokens, mask in zip(output[TOKENS_KEY], output[MASK_KEY], strict=True):
            ids = tuple(tokens[mask.bool()].tolist())
            if (task_id, ids) not in self._seen_tokens:
                self._seen_tokens.add((task_id, ids))
                decoded = self._tokenizer.decode(ids, skip_special_tokens=False)
                self._seen.setdefault(str(task_id), {})[decoded] = len(ids)
        return output


def main() -> None:
    config = json.loads(Path(read_arg("instructions", remove=True)).read_text())
    overrides = {int(task_id): text for task_id, text in config["instructions"].items()}
    score_goals = {int(task_id): targets for task_id, targets in config.get("score_goals", {}).items()}
    extra_goals = {int(task_id): goals for task_id, goals in config.get("extra_goals", {}).items()}
    track_targets = {int(task_id): names for task_id, names in config.get("track_targets", {}).items()}
    output_dir = Path(read_arg("output_dir"))
    current_task: dict[str, int | None] = {"id": None}
    seen: dict[str, dict[str, int]] = {}

    def patch_call(env, task_id: int) -> None:
        # Intercept env.call in the main process; parallel envs live in subprocesses we can't patch.
        real_call = env.call

        def call(name, *args, **kwargs):
            current_task["id"] = task_id
            if name == "task_description" and task_id in overrides:
                return [overrides[task_id]] * env.num_envs
            return real_call(name, *args, **kwargs)

        env.call = call

    real_make_env = ev.make_env

    def make_env_with_override(*args, **kwargs):
        envs = real_make_env(*args, **kwargs)
        missing = set(overrides) - {task_id for suite in envs.values() for task_id in suite}
        if missing:
            raise SystemExit(f"instructions given for tasks not being evaluated: {sorted(missing)}")
        for suite_name, suite in envs.items():
            for task_id, env in suite.items():
                patch_call(env, task_id)
                if task_id in score_goals:
                    if not hasattr(env, "_env_fns"):
                        raise SystemExit("score_goals needs parallel envs: set --eval.batch_size above 1")
                    env._env_fns = [
                        partial(
                            make_scored_env,
                            fn,
                            suite_name,
                            score_goals[task_id],
                            extra_goals.get(task_id, {}),
                            track_targets.get(task_id, []),
                            str(output_dir / "goal_scores"),
                        )
                        for fn in env._env_fns
                    ]
        return envs

    real_make_processors = ev.make_pre_post_processors

    def make_processors_with_recording(*args, **kwargs):
        preprocessor, postprocessor = real_make_processors(*args, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(kwargs["policy_cfg"].vlm_model_name)
        return RecordingPreprocessor(preprocessor, tokenizer, current_task, seen), postprocessor

    def write_seen() -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        report = {"condition": config.get("condition"), "requested": config["instructions"], "seen": seen}
        (output_dir / "instructions_seen.json").write_text(json.dumps(report, indent=2))

    atexit.register(write_seen)
    ev.make_env = make_env_with_override
    ev.make_pre_post_processors = make_processors_with_recording
    ev.main()


if __name__ == "__main__":
    main()
