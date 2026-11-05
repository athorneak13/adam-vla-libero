"""Check that composition goals can be scored: each must be false at the start and true once achieved.

For each candidate, tests every start state of the chosen simulated task, then teleports the object onto its
target in one scene, lets physics settle with the arm still, and re-evaluates the predicate. The teleport
checks the scorer only. It does not show that the robot can do the task.

Usage: check_composition_goals.py <candidates.json> <out.json>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

SUITE = "libero_goal"
SETTLE_STEPS = 40
DROP_HEIGHT = 0.03


def target_position(problem, target: str) -> np.ndarray:
    state = problem.object_states_dict[target]
    if target in problem.objects_dict:
        return np.array(problem.sim.data.body_xpos[problem.obj_body_id[target]])
    return np.array(state.get_geom_state()["pos"])


def teleport(problem, object_name: str, position: np.ndarray) -> None:
    joint = problem.objects_dict[object_name].joints[-1]
    qpos = np.array(problem.sim.data.get_joint_qpos(joint))
    qpos[:3] = position
    problem.sim.data.set_joint_qpos(joint, qpos)
    problem.sim.forward()


def main() -> None:
    candidates = json.loads(Path(sys.argv[1]).read_text())["candidates"]
    suite = benchmark.get_benchmark_dict()[SUITE]()
    report = []
    for candidate in candidates:
        task = suite.get_task(candidate["sim_task"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
        problem = env.env
        goal = candidate["goal"]
        predicate = ["on", goal["object"], goal["target"]]

        met_at_start = 0
        states = suite.get_task_init_states(candidate["sim_task"])
        for state in states:
            env.reset()
            env.set_init_state(state)
            met_at_start += bool(problem._eval_predicate(predicate))

        env.reset()
        env.set_init_state(states[0])
        position = target_position(problem, goal["target"]) + np.array([0, 0, DROP_HEIGHT + goal.get("lift", 0.0)])
        teleport(problem, goal["object"], position)
        for _ in range(SETTLE_STEPS):
            env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
        met_after_teleport = bool(problem._eval_predicate(predicate))
        final = np.array(problem.sim.data.body_xpos[problem.obj_body_id[goal["object"]]])
        env.close()

        row = {
            "instruction": candidate["instruction"],
            "sim_task": candidate["sim_task"],
            "predicate": predicate,
            "met_at_start": met_at_start,
            "n_start_states": len(states),
            "met_after_teleport": met_after_teleport,
            "object_position_after_settling": final.round(3).tolist(),
        }
        report.append(row)
        print(row, flush=True)
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
