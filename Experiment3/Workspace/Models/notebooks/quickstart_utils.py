"""Helpers for quickstart.ipynb: run the CLI, load CV runs, draw plots.

Kept out of the notebook so the notebook reads as a sequence of steps.
Every command runs from Models/ (the CLI path convention).
"""

import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parents[1]
K_VALUES = (3, 5, 10)
METRICS = [f"{n}@{k}" for n in ("precision", "recall", "ndcg", "hit") for k in K_VALUES] + ["auc"]
COLORS = ["#2a78d6", "#008300", "#eb6834", "#4a3aa7"]


def setup():
    """chdir to Models/ and make src/ importable. Returns MODELS_DIR."""
    os.chdir(MODELS_DIR)
    sys.path.insert(0, str(MODELS_DIR / "src"))
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
    return MODELS_DIR


# --------------------------------------------------------------------------
# Running the CLI
# --------------------------------------------------------------------------
_KEEP = re.compile(r"FOLD|Epoch|loss|recall|ndcg|Best|Early|per-fold|Error|Traceback", re.I)


def stream(cmd, verbose=True):
    """Run a command and print its output live. Raises if the exit code is not 0."""
    print("$", " ".join(cmd), "\n")
    t0 = time.time()
    p = subprocess.Popen(
        cmd,
        cwd=MODELS_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    for line in p.stdout:
        if "it/s" in line and "100%" not in line:  # drop intermediate tqdm redraws
            continue
        if verbose or _KEEP.search(line):
            print(line, end="")
    rc = p.wait()
    print(f"\n[exit {rc}] {time.time() - t0:.0f}s")
    if rc != 0:
        raise RuntimeError(f"command failed (exit {rc})")


def stratified_flag(shared):
    return "--stratified" if shared["stratified"] else "--no-stratified"


def run_causal_discovery(shared, rerun=False, jobs=1, verbose=True):
    """Global LiNGAM fit (skipped if the artifact exists) + one fit per CV fold."""
    from configs.config import CAUSAL_MODEL_PATH

    py = sys.executable
    if rerun or not (MODELS_DIR / CAUSAL_MODEL_PATH).exists():
        stream([py, "src/run_causal_discovery.py"], verbose)
    else:
        print(f"[reuse] global artifact {CAUSAL_MODEL_PATH}")
    stream(
        [
            py,
            "src/run_causal_discovery.py",
            "--cv",
            "--n_folds",
            str(shared["n_folds"]),
            stratified_flag(shared),
            "--causal_jobs",
            str(jobs),
        ],
        verbose,
    )


def find_run(run_root, tag):
    """Newest finished CV dir for this tag under run_root, else None."""
    hits = sorted(glob.glob(str(Path(run_root) / f"cv_{tag}_*" / "cv_results.json")))
    return Path(hits[-1]).parent if hits else None


def run_cv(tag, shared, run_root, interactions=None, extra=(), force=False, verbose=True):
    """Train + evaluate with `main.py train --cv`. Reuses a finished run unless force."""
    done = find_run(run_root, tag)
    if done and not force:
        print(f"[reuse] {done}  (force=True retrains)")
        return done
    s = shared
    cmd = [
        sys.executable,
        "src/main.py",
        "train",
        "--cv",
        "--n_folds",
        s["n_folds"],
        "--cv_epochs",
        s["cv_epochs"],
        "--loss",
        s["loss"],
        "--gnn_type",
        s["gnn_type"],
        "--adj_type",
        s["adj_type"],
        "--lr",
        s["lr"],
        "--batch_size",
        s["batch_size"],
        "--decay",
        s["decay"],
        "--patience",
        s["patience"],
        "--embed_size",
        s["embed_size"],
        "--dropout",
        s["dropout"],
        "--bpr_lambda",
        s["bpr_lambda"],
        stratified_flag(s),
        "--run_tag",
        tag,
        "--checkpoint_root",
        run_root,
    ]
    cmd = [str(x) for x in cmd]
    if interactions:
        cmd += ["--interactions", *interactions]
    cmd += list(extra)
    stream(cmd, verbose)
    return find_run(run_root, tag)


# --------------------------------------------------------------------------
# Reading results
# --------------------------------------------------------------------------
def load_run(cv_dir):
    """Returns (aggregate results, list of per-fold results)."""
    cv_dir = Path(cv_dir)
    res = json.load(open(cv_dir / "cv_results.json"))
    folds = [
        json.load(open(cv_dir / f"fold_{i + 1}" / "results.json")) for i in range(res["n_folds"])
    ]
    return res, folds


# --------------------------------------------------------------------------
# Step 0 plots: data
# --------------------------------------------------------------------------
def plot_data_overview(df):
    from configs.config import BFI_COLS, TIPI_COLS

    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    df["Rating score"].plot.hist(bins=11, ax=ax[0, 0], color=COLORS[0])
    ax[0, 0].set_title("Rating score")
    df.groupby("Participant ID").size().plot.hist(ax=ax[0, 1], color=COLORS[1])
    ax[0, 1].set_title("interactions per user")
    df.groupby("eHMI ID").size().plot.hist(ax=ax[0, 2], color="#eda100")
    ax[0, 2].set_title("interactions per item")
    df.drop_duplicates("Participant ID")[TIPI_COLS].plot.box(ax=ax[1, 0])
    ax[1, 0].set_title("user TIPI")
    ax[1, 0].tick_params(axis="x", rotation=45)
    df[BFI_COLS].plot.box(ax=ax[1, 1])
    ax[1, 1].set_title("perceived BFI (item perception)")
    piv = df.pivot_table(index="Participant ID", columns="eHMI ID", values="Rating score")
    im = ax[1, 2].imshow(piv.values, aspect="auto", cmap="viridis")
    ax[1, 2].set_title("user x item rating matrix")
    ax[1, 2].grid(False)
    plt.colorbar(im, ax=ax[1, 2])
    plt.tight_layout()
    plt.show()
    print(f"rating matrix density: {piv.notna().values.mean():.2%}")


def build_dataset(adj_type):
    """Run the same preprocessing the CV trainer uses. Returns the dict from get_train_data()."""
    from configs.config import CAUSAL_MODEL_PATH, DATABASE_PATH, INTERACTION_TYPES
    from utility.dataloader import eHMIDataset
    from utility.helper import load_interaction_norm_stats

    stats = load_interaction_norm_stats(CAUSAL_MODEL_PATH)  # None before step 1
    print(
        "target z-scoring:",
        "shared causal stats" if stats is not None else "per-split (no causal stats yet)",
    )
    ds = eHMIDataset(
        data_path=str(DATABASE_PATH),
        interaction_types=list(INTERACTION_TYPES),
        test_size=0.0,
        adj_type=adj_type,
        normalize_interactions=True,
        interaction_norm_stats=stats,
    )
    return ds.get_train_data()


def summarize_dataset(data):
    print("\n=== prepared dataset ===")
    print(
        f"users={data['n_users']} items={data['n_items']} | "
        f"user features {tuple(data['user_features'].shape)} | item features {tuple(data['item_features'].shape)}"
    )
    fig, ax = plt.subplots(
        1, len(data["interactions"]), figsize=(4 * len(data["interactions"]), 3)
    )
    for a, (t, arr) in zip(ax, data["interactions"].items()):
        v = arr[:, 2:]
        nnz = [int(m._nnz()) for m in data["adj_matrices"][t]]
        print(
            f"  {t:20s} rows={arr.shape[0]:4d} targets={v.shape[1]} range=[{v.min():.2f}, {v.max():.2f}] adj nnz={nnz}"
        )
        a.hist(v.ravel(), bins=30, color=COLORS[3])
        a.set_title(f"{t}\n(normalized targets)")
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------
# Step 1 display: causal artifacts
# --------------------------------------------------------------------------
def show_causal_artifacts(n_figs=2):
    from IPython.display import Image, display

    out = MODELS_DIR / "causal_outputs"
    adj = np.load(out / "models/lingam_causal_model_robust_adjacency_matrix.npy")
    print(
        f"robust adjacency matrix {adj.shape}, non-zero edges: {int((np.abs(adj) > 1e-8).sum())}"
    )
    try:
        display(pd.read_csv(out / "models/lingam_causal_model_causal_effects.csv").head(15))
    except FileNotFoundError:
        print("causal effects csv not found")
    for f in sorted(glob.glob(str(out / "figures/causal_graphs/*.png")), key=os.path.getmtime)[
        -n_figs:
    ]:
        print(f)
        display(Image(f, width=700))


# --------------------------------------------------------------------------
# Steps 2-4 plots: one run
# --------------------------------------------------------------------------
def plot_run(cv_dir, title):
    """Training loss per fold, then best-checkpoint metrics per fold and mean +- std."""
    res, folds = load_run(cv_dir)
    keys = ["total"] + [k for k in folds[0]["loss_history"] if k != "total"]
    fig, ax = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.2), squeeze=False)
    for j, key in enumerate(keys):
        for i, f in enumerate(folds):
            ax[0, j].plot(f["loss_history"][key], lw=1.2, label=f"fold {i + 1}")
        ax[0, j].set_title(key)
        ax[0, j].set_xlabel("epoch")
    ax[0, 0].legend(fontsize=7)
    ax[0, 0].set_ylabel("train loss")
    fig.suptitle(f"{title}: training loss per fold", y=1.03)
    plt.tight_layout()
    plt.show()

    per_fold = pd.DataFrame([f["best_metrics"] for f in folds])
    per_fold.index = [f"fold {i + 1}" for i in per_fold.index]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.4), gridspec_kw={"width_ratios": [2, 1]})
    per_fold[[m for m in METRICS if m.endswith("@10")] + ["auc"]].plot.bar(
        ax=ax[0], rot=0, width=0.8
    )
    ax[0].set_title(f"{title}: best-checkpoint metrics per fold")
    ax[0].legend(fontsize=7, ncol=5)
    ax[1].barh(
        METRICS,
        [res["mean_metrics"][m] for m in METRICS],
        xerr=[res["std_metrics"][m] for m in METRICS],
        color=COLORS[0],
    )
    ax[1].invert_yaxis()
    ax[1].set_title("mean +- std over folds")
    plt.tight_layout()
    plt.show()
    print(
        f"CV time {res['cv_time']:.0f}s | best fold {res['best_fold'] + 1} | worst fold {res['worst_fold'] + 1}"
    )


# --------------------------------------------------------------------------
# Step 5: compare runs
# --------------------------------------------------------------------------
def summarize_runs(runs, out_dir):
    """runs: {label: cv_dir}. Returns (mean, std, per_fold) tables and saves them as CSV."""
    loaded = {n: load_run(d) for n, d in runs.items()}
    mean = pd.DataFrame({n: r["mean_metrics"] for n, (r, _) in loaded.items()}).T[METRICS]
    std = pd.DataFrame({n: r["std_metrics"] for n, (r, _) in loaded.items()}).T[METRICS]
    per_fold = pd.concat(
        {
            n: pd.DataFrame([f["best_metrics"] for f in fs])[METRICS]
            for n, (_, fs) in loaded.items()
        },
        names=["model", "fold"],
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mean.to_csv(out_dir / "summary_mean.csv")
    std.to_csv(out_dir / "summary_std.csv")
    per_fold.to_csv(out_dir / "per_fold_metrics.csv")
    return mean, std, per_fold


def plot_comparison(runs, mean, std, per_fold, out_dir):
    out_dir = Path(out_dir)
    names = list(runs)

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
    for a, metric in zip(ax, ("precision", "recall", "ndcg", "hit")):
        for i, n in enumerate(names):
            a.errorbar(
                K_VALUES,
                [mean.loc[n, f"{metric}@{k}"] for k in K_VALUES],
                yerr=[std.loc[n, f"{metric}@{k}"] for k in K_VALUES],
                marker="o",
                capsize=3,
                color=COLORS[i],
                label=n,
            )
        a.set_xticks(K_VALUES)
        a.set_xlabel("k")
        a.set_title(f"{metric}@k")
    ax[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "metrics_at_k.png", dpi=200, bbox_inches="tight")
    plt.show()

    fig, ax = plt.subplots(1, 3, figsize=(17, 3.6))
    for i, n in enumerate(names):
        v = per_fold.loc[n]["recall@10"].values
        ax[0].plot(range(1, len(v) + 1), v, marker="o", color=COLORS[i], label=n)
    ax[0].set_xlabel("fold")
    ax[0].set_title("recall@10 per fold (paired)")
    ax[0].legend(fontsize=7)
    mean["auc"].plot.bar(ax=ax[1], yerr=std["auc"], color=COLORS[: len(names)], rot=15, capsize=3)
    ax[1].set_title("AUC")
    for i, (n, d) in enumerate(runs.items()):
        folds = load_run(d)[1]
        length = max(len(f["loss_history"]["total"]) for f in folds)
        a = np.full((len(folds), length), np.nan)
        for j, f in enumerate(folds):
            h = f["loss_history"]["total"]
            a[j, : len(h)] = h
        ax[2].plot(np.nanmean(a, 0), color=COLORS[i], label=n)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("epoch")
    ax[2].set_title("mean total train loss over folds")
    plt.tight_layout()
    plt.savefig(out_dir / "per_fold_auc_loss.png", dpi=200, bbox_inches="tight")
    plt.show()
