"""
Evaluation metrics for recommendation systems.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def precision_at_k(r: list[int], k: int) -> float:
    """
    Calculate precision at k.

    Args:
        r: Binary relevance list (1 for relevant, 0 for not relevant)
        k: Top-k value

    Returns:
        Precision at k
    """
    assert k >= 1
    r = np.asarray(r)[:k] != 0
    if r.size != k:
        raise ValueError("Relevance score length < k")
    return np.mean(r)


def recall_at_k(r: list[int], k: int, all_pos_num: int) -> float:
    """
    Calculate recall at k.

    Args:
        r: Binary relevance list
        k: Top-k value
        all_pos_num: Total number of positive items

    Returns:
        Recall at k
    """
    r = np.asarray(r)[:k] != 0
    return np.sum(r) / all_pos_num if all_pos_num > 0 else 0.0


def ndcg_at_k(r: list[int], k: int, all_pos_num: int | None = None) -> float:
    """
    Calculate NDCG at k.

    Args:
        r: Binary relevance list (full ranking, sorted by score)
        k: Top-k value
        all_pos_num: Total positives (ground truth). IDCG uses min(all_pos_num, k)
            ideal hits, as in standard nDCG. Defaults to positives in r.

    Returns:
        NDCG at k
    """
    assert k >= 1
    r = np.asarray(r)
    if all_pos_num is None:
        all_pos_num = int(np.sum(r != 0))
    r = r[:k]

    if r.size:
        dcg = np.sum(r / np.log2(np.arange(2, r.size + 2)))
        idcg = np.sum(1 / np.log2(np.arange(2, min(int(all_pos_num), k) + 2)))
        return dcg / idcg if idcg > 0 else 0.0
    return 0.0


def hit_at_k(r: list[int], k: int) -> float:
    """
    Calculate hit rate at k.

    Args:
        r: Binary relevance list
        k: Top-k value

    Returns:
        Hit rate at k (1 if any hit, 0 otherwise)
    """
    r = np.asarray(r)[:k] != 0
    return 1.0 if np.sum(r) > 0 else 0.0


def auc(ground_truth: list[int] | np.ndarray, prediction: list[float] | np.ndarray) -> float:
    """
    Calculate AUC (Area Under Curve).
    Filters out infinite values (used for masking) before calculation.

    Args:
        ground_truth: Binary ground truth labels
        prediction: Prediction scores

    Returns:
        AUC score
    """
    # Convert to numpy arrays and flatten to ensure 1D
    gt_array = np.asarray(ground_truth).flatten()
    pred_array = np.asarray(prediction).flatten()

    # Ensure both arrays have the same length
    if len(gt_array) != len(pred_array):
        raise ValueError(
            f"Ground truth and prediction arrays must have the same length. "
            f"Got {len(gt_array)} and {len(pred_array)}"
        )

    # Filter out infinite values (used for masking training items)
    finite_mask = np.isfinite(pred_array)

    if np.sum(finite_mask) == 0:
        # If all values are infinite, return 0.5 (random performance)
        return 0.5

    # Filter both arrays to only include finite predictions
    filtered_gt = gt_array[finite_mask]
    filtered_pred = pred_array[finite_mask]

    # Check if we have both positive and negative samples
    if len(np.unique(filtered_gt)) < 2:
        # If all remaining samples have the same label, return 0.5
        return 0.5

    return roc_auc_score(filtered_gt, filtered_pred)


def calculate_ranking_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[float] | np.ndarray,
    k_values: list[int] = [5, 10, 20],
) -> dict:
    """
    Calculate multiple ranking metrics.

    Args:
        y_true: Binary relevance list
        y_pred: Prediction scores
        k_values: List of k values to evaluate

    Returns:
        Dictionary containing all metrics
    """
    # Convert to numpy arrays for consistent handling
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Sort by prediction scores
    # Stable descending sort: ties keep item-id order (no reversed-index bias)
    sorted_indices = np.argsort(-y_pred, kind="stable")
    sorted_labels = y_true[sorted_indices]

    metrics = {}
    n_pos = np.sum(y_true)

    for k in k_values:
        metrics[f"precision@{k}"] = precision_at_k(sorted_labels, k)
        metrics[f"recall@{k}"] = recall_at_k(sorted_labels, k, n_pos)
        metrics[f"ndcg@{k}"] = ndcg_at_k(sorted_labels, k, n_pos)
        metrics[f"hit@{k}"] = hit_at_k(sorted_labels, k)

    metrics["auc"] = auc(y_true, y_pred)

    return metrics
