# Sweep v3: does the causal head improve the model?

Date: 2026-12-10. Data: corrected 35-participant set. Results: `checkpoints/sweep_v3/` (one seed, best epoch chosen by `ndcg@5`).

## Question

Which configs (`adj_type` × `gnn_type`; `loss` is `mse` in the whole grid) support the ordering

causal (CE or ACE, default or multiple interactions) > default non-causal > multiple non-causal > single non-causal,

so that the sweep backs adding causal discovery? Multiple non-causal may be dropped from the chain where it breaks it.

## Method

For each of the 9 configs I tried the 8 causal variants (CE or ACE, default or multiple interactions, SEM frozen or trainable) against the three non-causal baselines. A variant passes when every step of the chain is strictly higher on `ndcg@3`, `ndcg@5` and `ndcg@10`. `hit` was tested the same way and separately.

## Result

| Rule | cv (5-fold) | single split | nosplit |
|---|---|---|---|
| Full chain, `ndcg@3/5/10` | `norm_gat`, `norm_sage`, `plain_gcn` | none | `pre_gcn`, `pre_sage` |
| Without the multiple step | 7 of 9 configs | `pre_gat`, `pre_sage` | 6 of 9 configs |
| Full chain on `ndcg` and `hit@3/5/10` | none | none | none |

- Three configs satisfy the full chain on `ndcg` in cv: `mse_norm_gat`, `mse_norm_sage` and `mse_plain_gcn`.
- No config passes in all three modes. Only `pre_sage` passes in all three once the multiple step is dropped.
- `hit` cannot carry the argument. `hit@10` ties at 0.943 to 0.971 and `hit@5` is often equal. The single-interaction model often has the highest `hit` (for example `hit@5` 0.938 against 0.876 in `norm_gat`). `hit@3` favours the causal variant only in `norm_gat`.
- `plain_sage` is the near miss: the causal variants beat the default baseline by a wide margin, but multiple non-causal falls below single non-causal on `ndcg@10` (0.420 against 0.438).

## Tables (cv means over 5 folds)

For each config the two best passing causal variants are shown where there are two. `plain_sage` has none, so its two best variants are shown. P is precision.

**mse_norm_gat**

| Model | ndcg@3 | ndcg@5 | ndcg@10 | hit@3 | hit@5 | hit@10 | P@3 | P@5 | P@10 |
|---|---|---|---|---|---|---|---|---|---|
| ACE (default, fs0) | 0.546 | 0.529 | 0.472 | 0.876 | 0.876 | 0.971 | 0.519 | 0.502 | 0.414 |
| default non-causal | 0.506 | 0.508 | 0.469 | 0.819 | 0.876 | 0.971 | 0.471 | 0.471 | 0.394 |
| multiple non-causal | 0.487 | 0.502 | 0.455 | 0.848 | 0.876 | 0.971 | 0.471 | 0.483 | 0.386 |
| single non-causal | 0.453 | 0.467 | 0.440 | 0.881 | 0.938 | 0.971 | 0.438 | 0.440 | 0.375 |

**mse_norm_sage**

| Model | ndcg@3 | ndcg@5 | ndcg@10 | hit@3 | hit@5 | hit@10 | P@3 | P@5 | P@10 |
|---|---|---|---|---|---|---|---|---|---|
| CE (default, fs1) | 0.548 | 0.543 | 0.482 | 0.848 | 0.905 | 0.971 | 0.529 | 0.525 | 0.430 |
| CE (default, fs0) | 0.541 | 0.527 | 0.472 | 0.905 | 0.905 | 0.971 | 0.529 | 0.508 | 0.418 |
| default non-causal | 0.512 | 0.502 | 0.459 | 0.914 | 0.943 | 0.943 | 0.489 | 0.465 | 0.383 |
| multiple non-causal | 0.462 | 0.472 | 0.435 | 0.824 | 0.914 | 0.943 | 0.440 | 0.443 | 0.373 |
| single non-causal | 0.373 | 0.425 | 0.398 | 0.738 | 0.943 | 0.943 | 0.390 | 0.441 | 0.363 |

**mse_plain_gcn**

| Model | ndcg@3 | ndcg@5 | ndcg@10 | hit@3 | hit@5 | hit@10 | P@3 | P@5 | P@10 |
|---|---|---|---|---|---|---|---|---|---|
| ACE (default, fs0) | 0.518 | 0.511 | 0.477 | 0.848 | 0.876 | 0.971 | 0.510 | 0.500 | 0.441 |
| CE (default, fs0) | 0.504 | 0.529 | 0.468 | 0.819 | 0.905 | 0.971 | 0.481 | 0.525 | 0.424 |
| default non-causal | 0.494 | 0.506 | 0.464 | 0.790 | 0.905 | 0.971 | 0.471 | 0.483 | 0.400 |
| multiple non-causal | 0.479 | 0.498 | 0.453 | 0.852 | 0.914 | 0.971 | 0.468 | 0.483 | 0.390 |
| single non-causal | 0.439 | 0.463 | 0.442 | 0.881 | 0.943 | 0.943 | 0.441 | 0.458 | 0.392 |

**mse_plain_sage** (near miss)

| Model | ndcg@3 | ndcg@5 | ndcg@10 | hit@3 | hit@5 | hit@10 | P@3 | P@5 | P@10 |
|---|---|---|---|---|---|---|---|---|---|
| CE (default, fs1) | 0.555 | 0.546 | 0.479 | 0.876 | 0.876 | 0.971 | 0.533 | 0.525 | 0.423 |
| CE (multiple, fs0) | 0.523 | 0.520 | 0.462 | 0.876 | 0.943 | 0.943 | 0.492 | 0.494 | 0.410 |
| default non-causal | 0.473 | 0.474 | 0.451 | 0.881 | 0.943 | 0.943 | 0.457 | 0.445 | 0.389 |
| multiple non-causal | 0.442 | 0.451 | 0.420 | 0.910 | 0.910 | 0.943 | 0.467 | 0.457 | 0.383 |
| single non-causal | 0.433 | 0.446 | 0.438 | 0.881 | 0.910 | 0.971 | 0.438 | 0.434 | 0.389 |

## What the tables support

- In cv the causal head raises `ndcg@3` by about 0.02 to 0.05 and `precision@3/5` by about 0.02 to 0.06 over default non-causal. Using all interactions beats using fewer on `ndcg` in these configs.
- The gains are small at `@10` (for example 0.472 against 0.469 in `norm_gat`) and absent on `hit`.

## Caveats

- One seed. Fold standard deviations on `ndcg@5` are 0.04 to 0.09, larger than most gaps.
- The three configs were chosen after seeing the results, which inflates the evidence.
- The passing configs are not the same across cv, single split and nosplit. Rankings of configs correlate weakly between modes (Spearman 0.04 to 0.29).
- Best-epoch selection uses `ndcg@5` computed on the evaluation data, so absolute numbers are optimistic.
- Robust causal graphs contain a few edges against the causal order (global: SQ4 and SQ5 in both directions). `SEMHead` ignores them, so they do not change predictions.

## Next step

Rerun the passing configs, their best causal variants and the baselines with several seeds, and report paired differences with confidence intervals.
