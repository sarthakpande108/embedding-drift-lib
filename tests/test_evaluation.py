import numpy as np
import pytest

from embedding_drift_lib.evaluation import retrieval_metrics


def test_perfect_ranking_returns_one_for_all_metrics():
    scores = np.array([[0.9, 0.8, 0.1], [0.7, 0.6, 0.2]])
    relevance = np.array([[2, 1, 0], [1, 0, 0]])
    result = retrieval_metrics(scores, relevance, k=2)
    assert result["recall@2"] == 1.0
    assert result["mrr@2"] == 1.0
    assert result["ndcg@2"] == 1.0


def test_metrics_penalize_missed_relevant_documents_and_bad_rank():
    scores = np.array([[0.1, 0.9, 0.8]])
    relevance = np.array([[1, 0, 1]])
    result = retrieval_metrics(scores, relevance, k=2)
    assert result["recall@2"] == 0.5
    assert result["mrr@2"] == 0.5
    assert 0.0 < result["ndcg@2"] < 1.0


def test_zero_relevant_documents_are_defined_as_zero_and_counted():
    result = retrieval_metrics(np.array([[0.3, 0.2]]), np.zeros((1, 2)), k=5)
    assert result["recall@5"] == 0.0
    assert result["mrr@5"] == 0.0
    assert result["ndcg@5"] == 0.0
    assert result["queries_without_relevant_documents"] == 1


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="k must"):
        retrieval_metrics(np.eye(2), np.eye(2), k=k)


def test_rejects_shape_mismatch_and_invalid_values():
    with pytest.raises(ValueError, match="same shape"):
        retrieval_metrics(np.eye(2), np.ones((2, 3)))
    with pytest.raises(ValueError, match="non-negative"):
        retrieval_metrics(np.eye(2), np.array([[1, -1], [0, 1]]))
    with pytest.raises(ValueError, match="finite real"):
        retrieval_metrics(np.array([[np.nan]]), np.array([[1]]))
