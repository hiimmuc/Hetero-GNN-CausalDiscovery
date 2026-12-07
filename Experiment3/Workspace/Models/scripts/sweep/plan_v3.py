"""Static plan for sweep v3: split (mode, tag) jobs of grid_selective across machines.

Greedy LPT on estimated hours (wall times from the v2 manifests) divided by machine
weight. Writes plan_v3/<machine>/<mode>.tags, longest job first. Run once; commit output.
Usage: python plan_v3.py <v2_checkpoints_dir>
"""

import json
import sys
from pathlib import Path

MACHINES = {"namdp15-d": 1.3, "namdp15-d1": 1.0, "datbq4-d": 1.0, "huylh5-d": 1.0, "anhdh35-d": 2.0}
MODES = ("cv", "single", "nosplit")

v2 = Path(sys.argv[1])
jobs = []
for mode in MODES:
    for line in open(v2 / f"sweep_v2_{mode}" / "manifest.jsonl"):
        r = json.loads(line)
        jobs.append((r["wall_time_s"] / 3600, mode, r["tag"]))
jobs.sort(reverse=True)

load = {m: 0.0 for m in MACHINES}
plan = {m: {mode: [] for mode in MODES} for m in MACHINES}
for h, mode, tag in jobs:
    m = min(MACHINES, key=lambda k: (load[k] + h) / MACHINES[k])
    load[m] += h
    plan[m][mode].append(tag)  # already longest-first

out = Path(__file__).parent / "plan_v3"
for m, modes in plan.items():
    (out / m).mkdir(parents=True, exist_ok=True)
    for mode, tags in modes.items():
        (out / m / f"{mode}.tags").write_text("".join(t + "\n" for t in tags))
    print(m, {mode: len(t) for mode, t in modes.items()}, f"est {load[m]:.0f} h-config, /weight {load[m]/MACHINES[m]:.0f}")
