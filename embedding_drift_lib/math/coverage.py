"""Coverage-gap metric for measuring query support in an embedding index."""

from numbers import Real

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def _validate_matrix(vectors, name: str) -> np.ndarray:
    """Return a finite, non-empty real-valued embedding matrix."""
    try:
        matrix = np.asarray(vectors)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a numeric 2D array") from exc

    if matrix.ndim != 2:
        raise ValueError(f"{name} must be 2D: (n_samples, embedding_dim)")
    if matrix.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if matrix.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature")
    if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix):
        raise ValueError(f"{name} must contain real numeric values")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def compute_coverage_gap(
    index_vectors: np.ndarray,
    query_vectors: np.ndarray,
    k: int = 3,
    threshold: float = 0.65,
) -> dict:
    """
    For each query, find its nearest neighbours in the index.
    If best cosine similarity < threshold, the query is "uncovered".

    Args:
        index_vectors: Sampled vectors from your corpus, shape (n_docs, dim).
        query_vectors: Recent query vectors, shape (n_queries, dim).
        k: Positive number of neighbours to inspect (capped at index size).
        threshold: Cosine similarity threshold in [-1, 1].

    Returns:
        Coverage-gap rate, mean and p10 best similarity, and uncovered indices.
    """
    index_vectors = _validate_matrix(index_vectors, "index_vectors")
    query_vectors = _validate_matrix(query_vectors, "query_vectors")
    if index_vectors.shape[1] != query_vectors.shape[1]:
        raise ValueError(
            "Embedding dimension mismatch: "
            f"index={index_vectors.shape[1]}, queries={query_vectors.shape[1]}"
        )

    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")

    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real):
        raise ValueError("threshold must be a finite number in [-1, 1]")
    threshold = float(threshold)
    if not np.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError("threshold must be a finite number in [-1, 1]")

    # Compute all pairwise cosine similarities: shape (n_queries, n_docs).
    sims = cosine_similarity(query_vectors, index_vectors)

    # k may exceed the number of available documents; inspect all available docs.
    top_k = np.sort(sims, axis=1)[:, -min(int(k), len(index_vectors)):]
    best_sims = top_k[:, -1]

    uncovered_mask = best_sims < threshold

    return {
        "coverage_gap_rate": round(float(uncovered_mask.mean()), 4),
        "mean_best_similarity": round(float(best_sims.mean()), 4),
        "p10_best_similarity": round(float(np.percentile(best_sims, 10)), 4),
        "uncovered_count": int(uncovered_mask.sum()),
        "total_queries": len(query_vectors),
        "uncovered_indices": np.where(uncovered_mask)[0][:20].tolist(),
    }
