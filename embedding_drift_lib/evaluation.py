"""Small, dependency-light retrieval quality metrics for offline RAG evaluation."""

from numbers import Real

import numpy as np


def _positive_k(k: int) -> int:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    return int(k)


def _matrix(values, name: str, *, numeric: bool) -> np.ndarray:
    try:
        result = np.asarray(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a numeric 2D array") from exc
    if result.ndim != 2 or not result.shape[0] or not result.shape[1]:
        raise ValueError(f"{name} must be a non-empty 2D array")
    if numeric and (
        not np.issubdtype(result.dtype, np.number)
        or np.iscomplexobj(result)
        or not np.isfinite(result).all()
    ):
        raise ValueError(f"{name} must contain finite real numeric values")
    return result


def retrieval_metrics(
    similarity_matrix: np.ndarray,
    relevance_matrix: np.ndarray,
    *,
    k: int = 5,
) -> dict[str, float]:
    """Compute macro Recall@k, MRR@k and nDCG@k across a query set.

    Rows represent queries and columns represent the same candidate documents
    in both matrices. Relevance may be binary or graded (non-negative).
    """
    k = _positive_k(k)
    scores = _matrix(similarity_matrix, "similarity_matrix", numeric=True).astype(float)
    relevance = _matrix(relevance_matrix, "relevance_matrix", numeric=True).astype(float)
    if scores.shape != relevance.shape:
        raise ValueError("similarity_matrix and relevance_matrix must have the same shape")
    if (relevance < 0).any():
        raise ValueError("relevance_matrix must be non-negative")

    cutoff = min(k, scores.shape[1])
    # Stable sorting makes tied-score behavior deterministic by document index.
    ranked = np.argsort(-scores, axis=1, kind="stable")[:, :cutoff]
    ranked_relevance = np.take_along_axis(relevance, ranked, axis=1)

    relevant_total = (relevance > 0).sum(axis=1)
    recall = np.divide(
        (ranked_relevance > 0).sum(axis=1),
        relevant_total,
        out=np.zeros(scores.shape[0], dtype=float),
        where=relevant_total > 0,
    )

    reciprocal_rank = np.zeros(scores.shape[0], dtype=float)
    for row_index, row in enumerate(ranked_relevance):
        hits = np.flatnonzero(row > 0)
        if hits.size:
            reciprocal_rank[row_index] = 1.0 / (int(hits[0]) + 1)

    discounts = 1.0 / np.log2(np.arange(cutoff, dtype=float) + 2.0)
    gains = np.power(2.0, ranked_relevance) - 1.0
    dcg = (gains * discounts).sum(axis=1)
    ideal_relevance = np.sort(relevance, axis=1)[:, ::-1][:, :cutoff]
    ideal_dcg = ((np.power(2.0, ideal_relevance) - 1.0) * discounts).sum(axis=1)
    ndcg = np.divide(dcg, ideal_dcg, out=np.zeros_like(dcg), where=ideal_dcg > 0)

    return {
        f"recall@{k}": float(recall.mean()),
        f"mrr@{k}": float(reciprocal_rank.mean()),
        f"ndcg@{k}": float(ndcg.mean()),
        "queries_without_relevant_documents": int((relevant_total == 0).sum()),
    }
