# CLAUDE.md

Guidance for Claude Code in this repository.

## Scope

Workspace for **Experiment 3**, an eHMI (external HMI) voice-perception study: stimuli, raw
data, EDA, feature engineering, and the main code — a GNN + causal-discovery recommender that
models how listeners perceive synthesized eHMI voices.

- `Experiment3/Workspace/Models/` — the modeling code; **all engineering work happens here**.
  `src/README.md` is the authoritative reference; read it first.
- `Experiment3/Workspace/EDA/`, `FeatureEngineering/` — notebooks and one-off scripts.
- `Experiment3/Workspace/Models/archive/GHCF/` — git submodule of the upstream implementation
  (`chenchongthu/GHCF`). Read-only; do not edit.

## Environment

Conda env `eHMI` (Python 3.10): `conda env create -f environment.yml && conda activate eHMI`.
Modeling-only deps: `pip install -r Experiment3/Workspace/Models/src/requirements.txt`.
Tests: `src/tests/` (pytest, not in `environment.yml`; run from `Models/`). No linter configured.

## Running

**Run every command from `Experiment3/Workspace/Models/`.** Paths in `src/configs/config.py`
resolve relative to it.

```bash
python src/main.py train                              # single split, all defaults
python src/main.py train --interactions RATING BFI_PERCEPTION
python src/main.py train --causal                     # GHCF_CE
python src/main.py train --ace                        # GHCF_ACE
python src/main.py train --cv --n_folds 5 --stratified --cv_epochs 200
python src/main.py evaluate --model_dir checkpoints/<run_dir>
python src/run_causal_discovery.py                    # offline LiNGAM artifacts
python src/cross_validation.py --analyze <cv_run_dir>
```

`--causal` and `--ace` are mutually exclusive, need the artifacts from
`run_causal_discovery.py`, and need `NORMALIZE_INTERACTIONS` (default on).

Sweeps (`scripts/sweep/`): `run_sweep.py` runs a grid (`grid_selective.py`, 99 configs) over
`--mode cv|single|nosplit` with a resumable manifest. `v3.sh` + `balance_v3.py` dispatched the
v3 sweep across machines. See `src/README.md` → Sweeps.

## Architecture

A causal DAG is discovered **offline**, then embedded in the GNN as a **differentiable head**,
so ranking losses back-propagate through the causal structure.

1. **Causal discovery** (`models/CausalModel.py`, `run_causal_discovery.py`): LiNGAM
   (`configs/causal_config.yaml`) on BFI-TIPI differences → mediators (MOS-X2 voice quality, SQ
   subjective quality) → Rating, with prior knowledge and bootstrap. Writes to `causal_outputs/`.
2. **Recommender** (`models/GHCF*.py`, `train.py`): GNN over a user-item graph with four
   relations (`RATING`, `BFI_PERCEPTION`, `VOICE_QUALITY`, `SUBJECTIVE_FEELING`).
   `CausalHead.SEMHead` is a linear SEM masked to the DAG, evaluated in causal order;
   `CausalMixin` feeds it BFI-TIPI differences from the GNN, all inside autograd.

Variants: `GHCF` (base), `GHCF_CE` (GNN on BFI only; other tasks via SEM head), `GHCF_ACE`
(GNN on all tasks; non-BFI blends GNN and causal heads, learnable or fixed weights),
`HeteroGNN` (GCN / GraphSAGE / GAT layers, `--gnn_type`).

CV mode precomputes causal discovery per fold (`utility/cv_causal.py`, cached in
`checkpoints/causal_fold_cache/`).

## Configuration

`src/configs/config.py` is the single source of truth; `utility/parser.py` takes its defaults
from it and CLI flags override. Defaults are deliberately compact (32-dim, one GNN layer,
strong dropout): ~35 users × ~50 items overfits easily. `SET` picks the data subset
(`data/35` default, `data/25` older). `SELECTION_METRIC` (`ndcg@5`) drives best-epoch
selection, early stopping and best-fold choice.

## Data and outputs

- `data/<SET>/database.xlsx` (+ `database_similarity.xlsx` for causal discovery) → loaded by
  `utility/dataloader.py`; processed tensors cached under `data/processed_*`.
- `checkpoints/` (gitignored): `sweep_v3/{cv,single,nosplit}/<tag>/` current sweep results with
  a `manifest.jsonl` per mode; `causal_fold_cache/`; `archive/` pre-correction results kept
  for reference. Ad-hoc runs write timestamped dirs here.
- `causal_outputs/`: global causal artifacts (`models/*.npy` are gitignored; regenerate with
  `run_causal_discovery.py`).
- Metrics: Precision/Recall/NDCG/Hit@{3,5,10}, AUC.

## Git

`Experiment3` is committed at the repo root with `environment.yml`. Commit GHCF submodule
changes separately.
