"""Ablation grid for the v3 sweep: 99 configs.

Axes: interaction_set x causal_mode x freeze_sem x adj_type x gnn_type, with
loss fixed to mse and bound_bfi fixed True (only when BFI_PERCEPTION is present).
Pruning rationale comes from matched-pair analysis of the earlier full sweep:
ace_fixed_* splits never beat `none`, bound_bfi=False was an active loss, mse
edged hybrid, adj_type "mean" was never a standout. freeze_sem stays free.
"""

from itertools import product

INTERACTION_SETS = {
    "default": ["RATING", "BFI_PERCEPTION", "VOICE_QUALITY", "SUBJECTIVE_FEELING"],
    "single": ["RATING"],
    "multiple": ["RATING", "BFI_PERCEPTION"],
}
CAUSAL_ARGS = {
    "none": [],
    "causal": ["--causal"],
    "ace_learnable": ["--ace", "--ace_weight_mode", "learnable"],
}
ADJ_TYPES = ["plain", "pre", "norm"]
GNN_TYPES = ["gcn", "sage", "gat"]
CV_COMMON_ARGS = ["--cv", "--n_folds", "5", "--stratified", "--cv_epochs", "500", "--patience", "50"]


def build_grid() -> list[dict]:
    grid = []
    for iset, interactions in INTERACTION_SETS.items():
        has_bfi = "BFI_PERCEPTION" in interactions
        for mode in CAUSAL_ARGS if has_bfi else ["none"]:
            for fs in [None] if mode == "none" else [True, False]:
                for adj, gnn in product(ADJ_TYPES, GNN_TYPES):
                    tag = "_".join(
                        [iset, mode, *([f"fs{int(fs)}"] if fs is not None else []), "mse", adj, gnn]
                    )
                    cli = ["--interactions", *interactions, *CV_COMMON_ARGS]
                    cli += ["--loss", "mse", "--adj_type", adj, "--gnn_type", gnn]
                    cli += CAUSAL_ARGS[mode]
                    if fs is not None:
                        cli.append("--freeze_sem" if fs else "--no-freeze_sem")
                    cli += ["--run_tag", tag]
                    if has_bfi:
                        cli.append("--bound_bfi")
                    grid.append(
                        {
                            "tag": tag,
                            "interaction_set": iset,
                            "causal_mode": mode,
                            "bound_bfi": True if has_bfi else None,
                            "freeze_sem": fs,
                            "loss": "mse",
                            "adj_type": adj,
                            "gnn_type": gnn,
                            "cli_args": cli,
                        }
                    )
    return grid
