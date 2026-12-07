#!/bin/bash
# Sweep v3 driver, run from namdp15-d. Usage: v3.sh <prep|start|status|stop|collect> [machine ...]
# Default machines: all five. Plan: plan_v3/<machine>/<mode>.tags (see plan_v3.py).
set -u
declare -A REPO=( [namdp15-d]="Workspace/Personal/IEEE-TAC/workspace/APMV-exp3-v3"
  [namdp15-d1]="Workspace/Personal/APMV-exp3-v3" [datbq4-d]="Workspace/Personal/APMV-exp3-v3"
  [huylh5-d]="Workspace/Personal/APMV-exp3-v3" [anhdh35-d]="Workspace/Personal/APMV-exp3-v3" )
declare -A PYBIN=( [namdp15-d]="~/miniconda3/envs/eHMI/bin" [namdp15-d1]="~/Workspace/Personal/APMV-exp3/.venv/bin"
  [datbq4-d]="~/miniconda3/envs/eHMI/bin" [huylh5-d]="~/miniconda3/envs/eHMI/bin" [anhdh35-d]="~/miniconda3/envs/eHMI/bin" )
declare -A WORKERS=( [namdp15-d]=10 [namdp15-d1]=10 [datbq4-d]=10 [huylh5-d]=10 [anhdh35-d]=20 )
M=Experiment3/Workspace/Models
cmd=${1:?usage}; shift; machines=${*:-namdp15-d namdp15-d1 datbq4-d huylh5-d anhdh35-d}
run() { local m=$1; shift; if [ "$m" = namdp15-d ]; then bash -c "$*"; else ssh -o BatchMode=yes "$m" "$*"; fi; }
SRC="$(cd "$(dirname "$0")/../../../../.." && pwd)"   # local worktree root

for m in $machines; do
  echo "== $m: $cmd"
  repo=${REPO[$m]}; py=${PYBIN[$m]}; hr="~/$repo"
  case $cmd in
  prep)  # code + env + data to the machine (no GPU use, no job started)
    [ "$m" = namdp15-d ] && continue
    run $m "mkdir -p $hr ~/.local/lib/python3.10/site-packages ~/miniconda3/envs/eHMI"
    rsync -a --exclude checkpoints --exclude __pycache__ --exclude .git "$SRC/" "$m:$repo/" 2>&1 | tail -1
    if [ "${PYBIN[$m]}" != "${PYBIN[namdp15-d1]}" ]; then
      run $m "test -x $py/python" || { rsync -a ~/miniconda3/envs/eHMI/ "$m:miniconda3/envs/eHMI/"; rsync -a --exclude __pycache__ ~/.local/lib/python3.10/site-packages/ "$m:.local/lib/python3.10/site-packages/"; }
    fi
    run $m "cd $hr/$M && PATH=$py:\$PATH python -c 'import torch,lingam;print(torch.cuda.is_available())' && md5sum data/35/database.xlsx data/35/database_similarity.xlsx data/25/database.xlsx data/25/database_similarity.xlsx causal_outputs/models/*normalization_stats.csv src/configs/causal_config.yaml | md5sum" ;;
  start)
    tot=0; for mode in cv single nosplit; do n=$(wc -l < "$SRC/$M/scripts/sweep/plan_v3/$m/$mode.tags"); eval "n_$mode=$n"; tot=$((tot+n)); done
    for mode in cv single nosplit; do
      eval "n=\$n_$mode"; w=$(( (WORKERS[$m]*n + tot/2) / tot )); [ $w -lt 1 ] && w=1
      run $m "cd $hr/$M && export PATH=$py:\$PATH GRID_TAGS_FILE=scripts/sweep/plan_v3/$m/$mode.tags && nohup python scripts/sweep/run_sweep.py --grid_module list --mode $mode --sweep_id v3_${mode}_$m --workers $w > sweep_v3_${mode}.out 2>&1 < /dev/null &"
      echo "  $mode: $n configs, $w workers"
    done ;;
  status)
    run $m "cd $hr/$M && for mode in cv single nosplit; do f=checkpoints/sweep_v3_\${mode}_$m/manifest.jsonl; echo \"\$mode \$( [ -f \$f ] && wc -l < \$f || echo 0 )/\$(wc -l < scripts/sweep/plan_v3/$m/\$mode.tags)\"; done | tr '\n' ' '; echo; pgrep -fc '[r]un_sweep.py'" ;;
  stop)
    run $m "for i in 1 2 3; do pkill -f '[r]un_sweep.py'; pkill -f '[s]rc/main.py train'; pkill -f '[r]un_causal_discovery'; sleep 2; done; echo stopped" ;;
  collect)  # pull manifests to the local worktree: checkpoints/v3_collected/<machine>/
    mkdir -p "$SRC/$M/checkpoints/v3_collected/$m"
    [ "$m" = namdp15-d ] && { cp "$SRC/$M"/checkpoints/sweep_v3_*_"$m"/manifest.jsonl "$SRC/$M/checkpoints/v3_collected/$m/" 2>/dev/null; continue; }
    rsync -a --include='sweep_v3_*/' --include='manifest.jsonl' --exclude='*' "$m:$repo/$M/checkpoints/" "$SRC/$M/checkpoints/v3_collected/$m/" ;;
  esac
done
