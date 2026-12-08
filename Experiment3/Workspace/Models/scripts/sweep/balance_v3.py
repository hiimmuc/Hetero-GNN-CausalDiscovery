"""Work-stealing balancer for sweep v3 (run on namdp15-d, leave running).

Every tick: when a machine has free job slots (a mode queue ran dry), it takes the
not-yet-started tail of the busiest machine's queue and runs it as an extra sweep
`v3_<mode>_<thief>_s<n>`. The donor's own process still holds the stolen tags in memory,
so the balancer kills the donor's duplicate if it ever launches one.
Exits when every config is done; then pulls manifests with v3.sh collect.
Usage: python balance_v3.py <v2_checkpoints_dir> [tick_seconds]
"""

import json
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = "Experiment3/Workspace/Models"
# Keep in sync with v3.sh: repo (relative to ~), python bin, max concurrent jobs, cores.
CFG = {
    "namdp15-d": ("Workspace/Personal/IEEE-TAC/workspace/APMV-exp3-v3", "~/miniconda3/envs/eHMI/bin", 18, 32),
    "namdp15-d1": ("Workspace/Personal/APMV-exp3-v3", "~/Workspace/Personal/APMV-exp3/.venv/bin", 20, 24),
    "datbq4-d": ("Workspace/Personal/APMV-exp3-v3", "~/miniconda3/envs/eHMI/bin", 21, 24),
    "anhdh35-d": ("Workspace/Personal/APMV-exp3-v3", "~/miniconda3/envs/eHMI/bin", 42, 48),
}
MODES = ("cv", "single", "nosplit")
MIN_RAM_KB = 12 * 1024 * 1024
STATE = HERE.parents[1] / "checkpoints" / "balance_v3.json"  # {"stolen": {donor|mode: [tags]}, "n": int}

SNAP = r"""
import json,os,glob
out={}
for d in glob.glob("checkpoints/sweep_v3_*"):
    ok=[]
    p=d+"/manifest.jsonl"
    if os.path.exists(p):
        for l in open(p):
            if l.strip():
                r=json.loads(l)
                if r["status"]=="ok": ok.append(r["tag"])
    lg=d+"/logs"
    out[os.path.basename(d)[6:]]={"ok":ok,"started":[f[:-4] for f in os.listdir(lg)] if os.path.isdir(lg) else []}
print(json.dumps(out))
"""


def sh(m, cmd, timeout=90):
    argv = ["bash", "-c", cmd] if m == "namdp15-d" else ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", m, cmd]
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout).stdout


def snapshot(m):
    repo, py, _, _ = CFG[m]
    out = sh(m, f"cd ~/{repo}/{M} && PATH={py}:$PATH python -c {shlex.quote(SNAP)}; "
                "awk '/MemAvailable/{print \"MEM\",$2}' /proc/meminfo; ps -eo args | grep '[m]ain.py train'")
    snap, mem, running = {}, 0, []
    for line in out.splitlines():
        if line.startswith("{"):
            snap = json.loads(line)
        elif line.startswith("MEM "):
            mem = int(line.split()[1])
        elif "--run_tag" in line:
            a = line.split()
            tag = a[a.index("--run_tag") + 1]
            sweep = a[a.index("--checkpoint_root") + 1].split("/")[-2]  # sweep_<id>
            mode = "cv" if "--cv" in a else "nosplit" if "--test_size" in a and a[a.index("--test_size") + 1] == "0" else "single"
            running.append((mode, tag, sweep[6:]))
    return snap, mem, running


def queue(m, mode):
    f = HERE / "plan_v3" / m / f"{mode}.tags"
    return [t.strip() for t in f.read_text().split() if t.strip()]


def main():
    v2, tick = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 120
    hours = {(mode, r["tag"]): r["wall_time_s"] / 3600
             for mode in MODES for r in map(json.loads, open(v2 / f"sweep_v2_{mode}" / "manifest.jsonl"))}
    all_tags = {mode: {t for m in CFG for t in queue(m, mode)} for mode in MODES}
    st = json.loads(STATE.read_text()) if STATE.exists() else {"stolen": {}, "n": 0}
    t0, done0 = time.time(), None
    while True:
        with ThreadPoolExecutor(len(CFG)) as ex:
            snaps = dict(zip(CFG, ex.map(snapshot, CFG)))
        done = {mode: {t for _, (s, _, _) in snaps.items() for sw, v in s.items() if sw.startswith(f"v3_{mode}_") for t in v["ok"]} for mode in MODES}
        left_h = {mode: sum(hours[mode, t] for t in all_tags[mode] - done[mode]) for mode in MODES}
        total_left = sum(left_h.values())
        if done0 is None:
            done0 = total_left
        # donor duplicates of stolen tags
        for m, (s, mem, running) in snaps.items():
            for mode, tag, sw in running:
                if sw == f"v3_{mode}_{m}" and tag in st["stolen"].get(f"{m}|{mode}", []):
                    sh(m, f"pkill -f {shlex.quote(f'run_tag {tag} .*sweep_{sw}/ckpt')}")
                    print(f"  killed duplicate {m}/{mode}/{tag}")
        # unstarted tail of each donor queue
        unstarted = {}
        for m in CFG:
            for mode in MODES:
                started = set(snaps[m][0].get(f"v3_{mode}_{m}", {}).get("started", []))
                gone = set(st["stolen"].get(f"{m}|{mode}", []))
                unstarted[m, mode] = [t for t in queue(m, mode) if t not in started and t not in gone and t not in done[mode]]
        nrun = {m: len(snaps[m][2]) for m in CFG}
        pend_steal = {m: any(t not in set(snaps[m][0].get(sw, {}).get("started", [])) for sw, tags in st.get("steals", {}).get(m, {}).items() for t in tags) for m in CFG}
        for T in sorted(CFG, key=lambda x: CFG[x][2] - nrun[x], reverse=True):
            free = CFG[T][2] - nrun[T]
            if free < 2 or pend_steal[T] or snaps[T][1] < MIN_RAM_KB:
                continue
            cands = [(sum(hours[md, t] for t in unstarted[D, md]), D, md) for D in CFG for md in MODES if len(unstarted[D, md]) >= 2]
            if not cands:
                continue
            _, D, md = max(cands)
            k = min(free, len(unstarted[D, md]) // 2)
            tags = unstarted[D, md][-k:]
            st["n"] += 1
            sw = f"v3_{md}_{T}_s{st['n']}"
            repo, py, _, cores = CFG[T]
            tf = f"checkpoints/steal_{md}_{st['n']}.tags"
            sh(T, f"cd ~/{repo}/{M} && printf '%s\\n' {' '.join(tags)} > {tf} && export PATH={py}:$PATH GRID_TAGS_FILE={tf}; "
                  f"nohup python scripts/sweep/run_sweep.py --grid_module list --mode {md} --sweep_id {sw} --workers {k} "
                  f"--threads {max(1, cores // CFG[T][2])} --skip_causal_precompute > sweep_{sw}.out 2>&1 < /dev/null &")
            st["stolen"].setdefault(f"{D}|{md}", []).extend(tags)
            st.setdefault("steals", {}).setdefault(T, {})[sw] = tags
            nrun[T] += k
            unstarted[D, md] = unstarted[D, md][:-k]
            print(f"  steal: {T} takes {k} {md} from {D}")
        STATE.write_text(json.dumps(st))
        rate = (done0 - total_left) / max((time.time() - t0) / 3600, 1e-9)
        eta = f"{total_left / rate:.1f} h" if rate > 0 and time.time() - t0 > 1200 else "n/a"
        print(time.strftime("%H:%M"), " ".join(f"{md} {len(done[md])}/{len(all_tags[md])}" for md in MODES),
              "| run", " ".join(f"{m}:{nrun[m]}" for m in CFG), f"| left {total_left:.0f} v2-h, ETA {eta}", flush=True)
        if not any(nrun.values()) and not any(unstarted.values()):
            miss = {md: sorted(all_tags[md] - done[md]) for md in MODES}
            print("FINISHED. not ok:", {k: v for k, v in miss.items() if v})
            subprocess.run(["bash", str(HERE / "v3.sh"), "collect"])
            return
        time.sleep(tick)


if __name__ == "__main__":
    main()
