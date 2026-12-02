import numpy as np
import pytest

from embedding_drift_lib.math.coverage import compute_coverage_gap


def test_coverage_gap_reports_best_similarity_and_uncovered_queries():
    index = np.array([[1.0, 0.0], [0.0, 1.0]])
    queries = np.array([[1.0, 0.0], [-1.0, 0.0]])

    result = compute_coverage_gap(index, queries, threshold=0.5)

    assert result["coverage_gap_rate"] == 0.5
    assert result["uncovered_count"] == 1
    assert result["total_queries"] == 2
    assert result["uncovered_indices"] == [1]
    assert result["mean_best_similarity"] == 0.5


def test_coverage_gap_caps_k_to_available_index_vectors():
    index = np.array([[1.0, 0.0]])
    queries = np.array([[1.0, 0.0]])

    result = compute_coverage_gap(index, queries, k=10, threshold=0.9)

    assert result["coverage_gap_rate"] == 0.0


@pytest.mark.parametrize("k", [0, -1, 1.5, True, False])
def test_coverage_gap_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        compute_coverage_gap(np.eye(2), np.eye(2), k=k)


@pytest.mark.parametrize("threshold", [-1.01, 1.01, np.nan, np.inf, -np.inf, True])
def test_coverage_gap_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold must be"):
        compute_coverage_gap(np.eye(2), np.eye(2), threshold=threshold)


@pytest.mark.parametrize(
    "index,queries,message",
    [
        (np.array([1.0, 0.0]), np.eye(2), "index_vectors must be 2D"),
        (np.empty((0, 2)), np.eye(2), "index_vectors must contain at least one sample"),
        (np.eye(2), np.empty((0, 2)), "query_vectors must contain at least one sample"),
        (np.empty((2, 0)), np.empty((2, 0)), "must contain at least one feature"),
        (np.array([[np.nan, 0.0]]), np.array([[1.0, 0.0]]), "finite values"),
        (np.array([[1.0, 0.0]]), np.array([[np.inf, 0.0]]), "finite values"),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), "Embedding dimension mismatch"),
        (np.array([["a", "b"]]), np.array([[1.0, 0.0]]), "real numeric values"),
    ],
)
def test_coverage_gap_rejects_invalid_embedding_matrices(index, queries, message):
    with pytest.raises(ValueError, match=message):
        compute_coverage_gap(index, queries)
