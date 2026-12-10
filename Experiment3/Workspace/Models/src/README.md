# GHCF eHMI Recommendation

PyTorch implementation of a Graph Heterogeneous Collaborative Filtering (GHCF) recommender for eHMI voices, combined with LiNGAM causal discovery. It models four interaction types over a user-item graph: voice rating, perceived personality (BFI), perceived voice quality and subjective feeling. Optionally, a differentiable structural-equation model (SEM) built from the discovered causal graph predicts the non-personality interactions.

Run every command from `Models/` (the folder above `src/`). Paths in `configs/config.py` resolve relative to it.

## Layout

```text
src/
├── main.py                 CLI: train / evaluate
├── train.py                Trainer: training loop, early stopping, checkpoints
├── evaluate.py             Evaluator: load a checkpoint and report metrics
├── cross_validation.py     k-fold cross-validation and report generation
├── run_causal_discovery.py LiNGAM causal discovery entry point
├── configs/
│   ├── config.py           all defaults
│   └── causal_config.yaml  LiNGAM settings
├── models/
│   ├── GHCF.py             base multi-relational GNN
│   ├── GHCF_CE.py          GNN on BFI only; other tasks through the SEM head
│   ├── GHCF_ACE.py         GNN on all tasks; blends GNN and SEM head for non-BFI
│   ├── HeteroGNN.py        GCN / GraphSAGE / GAT layers and relation embeddings
│   ├── CausalModel.py      offline LiNGAM discovery
│   ├── CausalHead.py       SEM head built from the discovered DAG
│   └── CausalMixin.py      connects the GNN to the SEM head
├── utility/                dataloader, batching, metrics, GradNorm, plotting, CV causal cache
└── tests/                  test_cv_causal.py (pytest)
```

## Pipeline

1. **Causal discovery (offline, optional).** `run_causal_discovery.py` fits LiNGAM on the survey data. The graph runs from BFI-TIPI personality differences through mediators (voice quality, subjective quality) to the rating. Adjacency matrices and normalization statistics go to `causal_outputs/`.
2. **Recommender.** `main.py` builds the heterogeneous graph, trains a GHCF variant and reports ranking metrics. The causal variants load the stage-1 artifacts and embed the DAG as a differentiable SEM head, so the rating, quality and feeling losses train the GNN through the causal path.

## Models

| Class | Description |
| --- | --- |
| `GHCF` | Base model: embedding propagation over the user-item graph, one prediction head per interaction type. |
| `GHCF_CE` (`--causal`) | GNN trained on `BFI_PERCEPTION` only. Its BFI predictions become BFI-TIPI differences and pass through the SEM head to predict every other interaction. |
| `GHCF_ACE` (`--ace`) | GNN trained on all interactions. For non-BFI types it blends both heads: `pred = w_mlp * pred_gnn + w_causal * pred_causal`. Weights are a per-type learnable gate or fixed values. |
| `HeteroGNN` | Per-relation GCN, GraphSAGE or GAT layers (`--gnn_type`) and relation embeddings. |
| `CausalModel` | LiNGAM structure learning with prior knowledge, bootstrap, figures and artifact export. |
| `SEMHead` | Linear SEM masked to the discovered DAG, initialised from the LiNGAM coefficients and evaluated in causal order. |
| `CausalMixin` | Owns the `SEMHead` and computes rating, quality and feeling predictions inside autograd. |

## Configuration

`configs/config.py` is the single source of truth. `utility/parser.py` reads its defaults from there, and any CLI flag overrides them. Main groups:

- **Data**: `SET` (`"35"` all participants, `"25"` older subset), feature columns and scales, and `INTERACTION_TYPES` (`RATING`, `BFI_PERCEPTION`, `VOICE_QUALITY`, `SUBJECTIVE_FEELING`).
- **`GRAPH_CONFIG`**: embedding size 32, layer sizes, dropout, GNN type, attention heads, task loss weights, GradNorm. The defaults are small on purpose: with about 35 users and 50 items, larger models overfit.
- **Training**: `BATCH_SIZE`, `NUM_EPOCHS`, `LEARNING_RATE`, `WEIGHT_DECAY`, `EARLY_STOP_PATIENCE`, `EVAL_INTERVAL`, `RANDOM_SEED`, `TEST_SIZE`.
- **`SELECTION_METRIC`** (`ndcg@5`): picks the best epoch, drives early stopping and chooses the best fold.
- **`LOSS_MODE`**: `mse` regresses the rating; `hybrid` adds a BPR ranking term (`BPR_LAMBDA`, `BPR_NUM_NEG`). BFI, quality and feeling always use MSE.
- **`NORMALIZE_INTERACTIONS`**: normalizes targets (BFI min-max, others z-scored with the causal statistics). The causal models require it.
- **`ADJ_TYPE`**: adjacency normalization: `pre` (the reference GHCF), `norm`, `mean`, `plain`.
- **`CV_CONFIG`**: folds (5), stratification, epochs per fold.

## Commands

### Train

```bash
python src/main.py train                                        # defaults from config.py
python src/main.py train --interactions RATING BFI_PERCEPTION
python src/main.py train --embed_size 128 --lr 0.0001 --epoch 500
python src/main.py train --causal                               # GHCF_CE
python src/main.py train --ace                                  # GHCF_ACE, learnable blend
python src/main.py train --ace --ace_weight_mode fixed --ace_w_mlp 0.7 --ace_w_causal 0.3
python src/main.py train --loss hybrid --bpr_lambda 1.0 --use_gradnorm
```

| Flag | Default | Description |
| --- | --- | --- |
| `--interactions` | all four | Interaction types in the graph. |
| `--lr`, `--batch_size`, `--epoch`, `--decay` | config | Optimiser settings and maximum epochs. |
| `--patience` | `EARLY_STOP_PATIENCE` | Evaluations without improvement before stopping. |
| `--embed_size` | 32 | Embedding size. |
| `--gnn_type` | config | `gcn`, `sage` or `gat`. |
| `--n_heads` | config | Attention heads (`gat` only). |
| `--loss`, `--bpr_lambda` | `mse`, config | Rating loss and BPR weight. |
| `--use_gradnorm`, `--gradnorm_alpha` | off | GradNorm loss balancing. |
| `--causal` / `--ace` | off | Causal variants. Mutually exclusive. |
| `--ace_weight_mode` | `learnable` | `learnable` or `fixed`. |
| `--ace_w_mlp`, `--ace_w_causal` | config | Fixed blend weights. |
| `--causal_path`, `--causal_config` | config | Causal artifact and YAML. |
| `--normalize_interactions` | on | `--no-normalize_interactions` disables it. |

### Cross-validation

```bash
python src/main.py train --cv --n_folds 5 --stratified --cv_epochs 200
python src/cross_validation.py --analyze checkpoints/<cv_run_dir>   # rebuild report and plots
```

Per-fold causal discovery runs first and is cached in `checkpoints/causal_fold_cache/`. A run writes `cv_results.json`, `cv_summary.csv`, `cv_report.md` and `cv_metrics.png`.

| Flag | Default | Description |
| --- | --- | --- |
| `--cv` | off | k-fold cross-validation instead of one split. |
| `--n_folds`, `--stratified`, `--cv_epochs` | `CV_CONFIG` | Folds, stratification by interaction count, epochs per fold. |
| `--adj_type` | `ADJ_TYPE` | Adjacency normalization. |

### Evaluate

```bash
python src/main.py evaluate --model_dir checkpoints/<run_dir> [--checkpoint last_state.pth] [--k_values "[3,5,10]"]
```

### Causal discovery

```bash
python src/run_causal_discovery.py [--config src/configs/causal_config.yaml]
```

Fits LiNGAM, runs the bootstrap, prints the system of equations (standard and robust) and writes adjacency matrices, normalization statistics, figures and evaluation tables to `causal_outputs/`. `causal_config.yaml` sets the input file, feature partition (inputs, mediators, output), algorithm (`DirectLiNGAM` or `ICALiNGAM`), bootstrap parameters, prior knowledge and output formats. `bootstrap.enforce_acyclic` is `false`: bootstrap edges that contradict the fitted causal order can survive in the robust adjacency. `SEMHead` ignores them, because their parent value is not yet computed when the child is evaluated.

## Data and outputs

- **Input**: `data/<SET>/database.xlsx` and `database_similarity.xlsx` (the latter for causal discovery). Processed tensors are cached under `data/processed_*`.
- **Runs**: one folder per run under `checkpoints/` with `best_state.pth`, `last_state.pth`, TensorBoard logs and a JSON config snapshot. `checkpoints/` is gitignored.
- **Metrics**: Precision, Recall, NDCG and Hit at K = 3, 5, 10, plus AUC.
- **Causal artifacts**: `causal_outputs/` (`models/*.npy` is gitignored; regenerate with `run_causal_discovery.py`).

## Sweeps

`scripts/sweep/`, run from `Models/`:

- `grid_selective.py`: the 99-config ablation grid (`build_grid()`). `grid_seeds.py` takes a 16-config subset of it for multi-seed runs.
- `run_sweep.py --grid_module <name> --mode cv|single|nosplit [--seed N --workers N --shard i/n]`: runs the grid on a GPU-aware worker pool. It writes `checkpoints/sweep_<id>/manifest.jsonl` and resumes from it.

`checkpoints/sweep_v3/{cv,single,nosplit}/<tag>/` holds the current results (one seed, corrected data, best epoch by `ndcg@5`), with a `manifest.jsonl` per mode. `checkpoints/archive/` keeps earlier summaries.

## Notebooks and tests

- `notebooks/quickstart.ipynb`: the whole pipeline, step by step.
- `notebooks/sweep_analysis.ipynb`: summarises `checkpoints/sweep_v3`.
- `notebooks/plots.ipynb`: redraws the archived comparison figures.
- Tests: `src/tests/test_cv_causal.py`, run with pytest from `Models/`.

## Reference

The architecture adapts Chen et al., "Graph Heterogeneous Multi-Relational Recommendation" (AAAI 2021). The original implementation is a git submodule at `../archive/GHCF/`.
