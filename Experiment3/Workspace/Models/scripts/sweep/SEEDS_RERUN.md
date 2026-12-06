# Multi-seed confirmation rerun

Goal: check that causal (CE) / ACE beats default and single non-causal baselines
for the best + runner-up configs, over several CV seeds (v2 `sweep_v2_cv` = 1 seed).
Everything is mse loss, 5-fold stratified CV, 500 epochs, patience 50.

## Configs: 14 unique per seed (4 comparison tables)

Each table = model rows from these tags. For "multiple" the better of fs0/fs1 is
picked after the run (by mean ndcg@3/5/10).

| # | Table | Rows (tags, prefix `<set>_<mode>_<fs>_mse_<adj>_gat`) |
|---|---|---|
| 1 | Best: `plain_gat`, ACE fs0 | `default_ace_learnable_fs0_mse_plain_gat`; `multiple_ace_learnable_fs0/fs1_mse_plain_gat`; `default_none_mse_plain_gat`; `single_none_mse_plain_gat` |
| 2 | Runner-up 1: `pre_gat`, ACE fs0 | `default_ace_learnable_fs0_mse_pre_gat`; `multiple_ace_learnable_fs0/fs1_mse_pre_gat`; `default_none_mse_pre_gat`; `single_none_mse_pre_gat` |
| 3 | Runner-up 2: `pre_gat`, CE fs0 | `default_causal_fs0_mse_pre_gat`; `multiple_causal_fs0/fs1_mse_pre_gat`; `default_none_mse_pre_gat`; `single_none_mse_pre_gat` |
| 4 | Runner-up 3: `plain_gat`, ACE fs1 | `default_ace_learnable_fs1_mse_plain_gat`; `multiple_ace_learnable_fs0/fs1_mse_plain_gat`; `default_none_mse_plain_gat`; `single_none_mse_plain_gat` |

Unique tags (14), defined in `scripts/sweep/grid_seeds.py`:
- plain_gat (6): default_none, single_none, default_ace fs0, default_ace fs1, multiple_ace fs0, multiple_ace fs1
- pre_gat (8): default_none, single_none, default_ace fs0, multiple_ace fs0, multiple_ace fs1, default_causal fs0, multiple_causal fs0, multiple_causal fs1

## Run

```bash
git pull   # branch dev
conda env create -f environment.yml && conda activate eHMI   # first time
cd Experiment3/Workspace/Models                               # must run from here

python scripts/sweep/run_sweep.py --grid_module seeds --dry_run --seed 1   # expect 14 configs

# one sweep dir per seed; seeds 1..4 (seed 42 = default, already in sweep_v2_cv)
for s in 1 2 3 4; do
  python scripts/sweep/run_sweep.py --grid_module seeds --seed $s \
    --sweep_id seeds_s$s --workers 8 > seeds_s$s.out 2>&1
done
```

- `--seed N` sets env `EHMI_SEED` (CV split, init, per-fold causal-discovery cache key).
  Per-fold LiNGAM (5000 bootstraps/fold) is recomputed once per seed before training.
- `--workers`: with more VRAM raise it (default 16). Each job needs about 2 GB
  free (`MIN_FREE_MIB` guard); threads/worker = cpu_count // workers.
- Resumable: rerun the same command with the same `--sweep_id`; finished tags
  (status ok in `manifest.jsonl`) are skipped.
- Results: `checkpoints/sweep_seeds_s<N>/manifest.jsonl` (mean/std metrics per tag).
- Do not run seeds concurrently on one machine (they share the causal cache dir,
  keyed by seed, so it is safe but oversubscribes CPU/GPU).

## Analyse

Per tag, average each metric over seeds (optionally add `sweep_v2_cv` as a 42nd
seed only if its data matches the current `data/database.xlsx`). Then rebuild the
4 tables and run a paired test (e.g. Wilcoxon over seeds or over matched configs)
for CE/ACE vs default non-causal and vs single non-causal, on ndcg@3/5/10 and hit@3/5.
