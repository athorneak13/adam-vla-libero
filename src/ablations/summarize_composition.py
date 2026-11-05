"""Summarize tracked composition runs: which object the policy moved, and which destination the gripper approached.

Usage: summarize_composition.py <root> <out.json>
<root> holds <model>/<condition>/seed_<N>/goal_scores/*.jsonl, written by instruction_override.py with "track_targets".
"Moved" and "lifted" mean the object's largest displacement or rise from its start exceeded MOVE_THRESHOLD.
Gripper distances are to each destination's centre, so they are compared across instructions, not read as absolute.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

MOVE_THRESHOLD = 0.05  # metres
OBJECTS = {"bowl": "akita_black_bowl_1", "cream_cheese": "cream_cheese_1"}
DESTINATIONS = {"plate": "plate_1", "stove": "flat_stove_1_cook_region", "cabinet_top": "wooden_cabinet_1_top_side"}


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    report: dict = {}
    for condition_dir in sorted(root.glob("*/*")):
        model, condition = condition_dir.parts[-2], condition_dir.name
        episodes = [
            json.loads(line)
            for path in sorted(condition_dir.glob("seed_*/goal_scores/*.jsonl"))
            for line in path.read_text().splitlines()
        ]
        counts: dict[str, int] = defaultdict(int)
        distances: dict[str, list[float]] = defaultdict(list)
        for episode in episodes:
            for goal, step in episode["first_step_met"].items():
                counts[f"goal_met_{goal}"] += step is not None
            for label, name in OBJECTS.items():
                counts[f"{label}_moved"] += episode["max_displacement"][name] > MOVE_THRESHOLD
                counts[f"{label}_lifted"] += episode["max_lift"][name] > MOVE_THRESHOLD
            for label, name in DESTINATIONS.items():
                distances[label].append(episode["min_gripper_distance"][name])
        report.setdefault(model, {})[condition] = {
            "episodes": len(episodes),
            "counts": dict(sorted(counts.items())),
            "median_closest_gripper_distance_m": {
                label: round(statistics.median(values), 3) for label, values in distances.items()
            },
        }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
