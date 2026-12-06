"""Multi-seed confirmation grid: 16 configs covering the 4 comparison tables
(see SEEDS_RERUN.md). Reuses grid_selective.build_grid() so tags/args match the
main sweep exactly."""

from grid_selective import build_grid as _full

KEEP = {
    # plain_gat (tables 1 and 4)
    "default_none_mse_plain_gat",
    "single_none_mse_plain_gat",
    "default_ace_learnable_fs0_mse_plain_gat",
    "default_ace_learnable_fs1_mse_plain_gat",
    "multiple_ace_learnable_fs0_mse_plain_gat",
    "multiple_ace_learnable_fs1_mse_plain_gat",
    # pre_gat (tables 2 and 3)
    "default_none_mse_pre_gat",
    "single_none_mse_pre_gat",
    "default_ace_learnable_fs0_mse_pre_gat",
    "multiple_ace_learnable_fs0_mse_pre_gat",
    "multiple_ace_learnable_fs1_mse_pre_gat",
    "default_causal_fs0_mse_pre_gat",
    "multiple_causal_fs0_mse_pre_gat",
    "multiple_causal_fs1_mse_pre_gat",
    # not in any table; kept for fs0 vs fs1 comparison
    "default_causal_fs1_mse_pre_gat",
    "default_ace_learnable_fs1_mse_pre_gat",
}


def build_grid():
    out = [g for g in _full() if g["tag"] in KEEP]
    assert len(out) == len(KEEP), KEEP - {g["tag"] for g in out}
    return out
