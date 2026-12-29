"""Load labeled JSONL retrieval fixtures and evaluate embedding snapshots."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from embedding_drift_lib.evaluation import retrieval_metrics


def load_labeled_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load one query per JSONL row.

    Required row shape:
      {"query_id": "...", "query_embedding": [...],
       "candidates": [{"doc_id": "...", "embedding": [...], "relevance": 0|1|2}]}
    """
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            query_id = row.get("query_id")
            if not isinstance(query_id, str) or not query_id.strip():
                raise ValueError(f"{path}:{line_number}: query_id must be a non-empty string")
            if query_id in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate query_id {query_id!r}")
            seen_ids.add(query_id)
            query = _vector(row.get("query_embedding"), f"{path}:{line_number}: query_embedding")
            candidates = row.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"{path}:{line_number}: candidates must be a non-empty list")
            doc_ids: set[str] = set()
            candidate_vectors, relevance = [], []
            for candidate_index, candidate in enumerate(candidates):
                label = f"{path}:{line_number}: candidates[{candidate_index}]"
                if not isinstance(candidate, dict):
                    raise ValueError(f"{label} must be an object")
                doc_id = candidate.get("doc_id")
                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise ValueError(f"{label}.doc_id must be a non-empty string")
                if doc_id in doc_ids:
                    raise ValueError(f"{label}: duplicate doc_id {doc_id!r}")
                doc_ids.add(doc_id)
                vector = _vector(candidate.get("embedding"), f"{label}.embedding")
                if vector.shape != query.shape:
                    raise ValueError(f"{label}: embedding dimension does not match query")
                score = candidate.get("relevance")
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score) or score < 0:
                    raise ValueError(f"{label}.relevance must be a finite non-negative number")
                candidate_vectors.append(vector)
                relevance.append(float(score))
            rows.append({
                "query_id": query_id,
                "query_embedding": query,
                "doc_ids": [candidate["doc_id"] for candidate in candidates],
                "candidate_embeddings": np.vstack(candidate_vectors),
                "relevance": np.asarray(relevance, dtype=float),
            })
    if not rows:
        raise ValueError(f"{path}: dataset contains no query rows")
    return rows


def _vector(value: Any, label: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite numeric vector") from exc
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError(f"{label} must be a finite non-empty numeric vector")
    return vector


def evaluate_labeled_jsonl(path: str | Path, *, k: int = 5) -> dict[str, Any]:
    """Evaluate cosine-ranked candidates against human relevance labels."""
    rows = load_labeled_jsonl(path)
    score_rows, relevance_rows = [], []
    for row in rows:
        query = row["query_embedding"]
        documents = row["candidate_embeddings"]
        query_norm = np.linalg.norm(query)
        document_norms = np.linalg.norm(documents, axis=1)
        if query_norm == 0 or np.any(document_norms == 0):
            raise ValueError(f"query {row['query_id']!r}: cosine similarity is undefined for zero vectors")
        scores = (documents @ query) / (document_norms * query_norm)
        score_rows.append(scores)
        relevance_rows.append(row["relevance"])

    # Candidate counts can vary by query; evaluate each row independently and macro-average.
    per_query = [
        retrieval_metrics(scores.reshape(1, -1), relevance.reshape(1, -1), k=k)
        for scores, relevance in zip(score_rows, relevance_rows)
    ]
    metric_keys = [f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"]
    return {
        "queries": len(rows),
        "k": k,
        "metrics": {key: float(np.mean([item[key] for item in per_query])) for key in metric_keys},
        "queries_without_relevant_documents": sum(
            item["queries_without_relevant_documents"] for item in per_query
        ),
    }


def compare_labeled_jsonl(
    baseline_path: str | Path,
    current_path: str | Path,
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Compare two embedding snapshots over identical queries/candidates/qrels."""
    baseline_rows = load_labeled_jsonl(baseline_path)
    current_rows = load_labeled_jsonl(current_path)
    baseline_by_id = {row["query_id"]: row for row in baseline_rows}
    current_by_id = {row["query_id"]: row for row in current_rows}
    if baseline_by_id.keys() != current_by_id.keys():
        raise ValueError("baseline and current datasets must contain identical query_id values")

    # Align by query ID and document ID; never silently compare different qrels or pools.
    aligned_current = []
    for query_id, baseline in baseline_by_id.items():
        current = current_by_id[query_id]
        if baseline["doc_ids"] != current["doc_ids"]:
            raise ValueError(f"query {query_id!r}: candidate doc_id order differs")
        if not np.array_equal(baseline["relevance"], current["relevance"]):
            raise ValueError(f"query {query_id!r}: relevance labels differ")
        aligned_current.append(current)

    baseline_result = evaluate_labeled_jsonl(baseline_path, k=k)
    current_result = evaluate_labeled_jsonl(current_path, k=k)
    delta = {
        key: current_result["metrics"][key] - baseline_result["metrics"][key]
        for key in baseline_result["metrics"]
    }
    return {
        "baseline": baseline_result,
        "current": current_result,
        "delta_current_minus_baseline": delta,
        "interpretation": "Negative deltas indicate lower measured retrieval quality on this labeled query set.",
    }
