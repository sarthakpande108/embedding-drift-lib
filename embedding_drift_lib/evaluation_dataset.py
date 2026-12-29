"""Load labeled JSONL retrieval fixtures and evaluate embedding snapshots."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_labeled_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load one query per JSONL row with full qrels and retrieved candidates.

    Required row:
      {"query_id":"...", "query_embedding":[...],
       "relevance_judgments":{"doc-a":2,"doc-b":1},
       "candidates":[{"doc_id":"doc-a","embedding":[...]}, ...]}

    relevance_judgments must contain every known relevant document for the
    query, not only documents returned by the retriever.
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

            qrels = row.get("relevance_judgments")
            if not isinstance(qrels, dict):
                raise ValueError(f"{path}:{line_number}: relevance_judgments must be a doc_id-to-score object")
            normalized_qrels: dict[str, float] = {}
            for doc_id, score in qrels.items():
                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise ValueError(f"{path}:{line_number}: qrel document IDs must be non-empty strings")
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score) or score < 0:
                    raise ValueError(f"{path}:{line_number}: qrel scores must be finite non-negative numbers")
                if score > 0:
                    normalized_qrels[doc_id] = float(score)

            candidates = row.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"{path}:{line_number}: candidates must be a non-empty list")
            doc_ids: set[str] = set()
            candidate_vectors = []
            ordered_doc_ids = []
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
                candidate_vectors.append(vector)
                ordered_doc_ids.append(doc_id)
            rows.append({
                "query_id": query_id,
                "query_embedding": query,
                "doc_ids": ordered_doc_ids,
                "candidate_embeddings": np.vstack(candidate_vectors),
                "relevance_judgments": normalized_qrels,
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


def _rank_metrics(ranked_doc_ids: list[str], qrels: dict[str, float], k: int) -> dict[str, float]:
    ranked = ranked_doc_ids[:k]
    relevant_total = len(qrels)
    hits = [qrels.get(doc_id, 0.0) for doc_id in ranked]
    recall = sum(score > 0 for score in hits) / relevant_total if relevant_total else 0.0
    reciprocal_rank = next((1.0 / (index + 1) for index, score in enumerate(hits) if score > 0), 0.0)
    discounts = 1.0 / np.log2(np.arange(len(ranked), dtype=float) + 2.0)
    dcg = float(np.sum((np.power(2.0, np.asarray(hits)) - 1.0) * discounts))
    ideal = sorted(qrels.values(), reverse=True)[:k]
    ideal_discounts = 1.0 / np.log2(np.arange(len(ideal), dtype=float) + 2.0)
    idcg = float(np.sum((np.power(2.0, np.asarray(ideal)) - 1.0) * ideal_discounts))
    return {"recall": recall, "mrr": reciprocal_rank, "ndcg": dcg / idcg if idcg else 0.0}


def evaluate_labeled_jsonl(path: str | Path, *, k: int = 5) -> dict[str, Any]:
    """Evaluate cosine-ranked candidates against complete per-query qrels."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    rows = load_labeled_jsonl(path)
    per_query = []
    for row in rows:
        query = row["query_embedding"]
        documents = row["candidate_embeddings"]
        query_norm = np.linalg.norm(query)
        document_norms = np.linalg.norm(documents, axis=1)
        if query_norm == 0 or np.any(document_norms == 0):
            raise ValueError(f"query {row['query_id']!r}: cosine similarity is undefined for zero vectors")
        scores = (documents @ query) / (document_norms * query_norm)
        order = np.argsort(-scores, kind="stable")
        ranked_doc_ids = [row["doc_ids"][int(index)] for index in order]
        per_query.append(_rank_metrics(ranked_doc_ids, row["relevance_judgments"], k))

    metric_names = {"recall": f"recall@{k}", "mrr": f"mrr@{k}", "ndcg": f"ndcg@{k}"}
    return {
        "queries": len(rows),
        "k": k,
        "metrics": {
            output_name: float(np.mean([item[input_name] for item in per_query]))
            for input_name, output_name in metric_names.items()
        },
        "queries_without_relevant_documents": sum(not row["relevance_judgments"] for row in rows),
    }


def compare_labeled_jsonl(
    baseline_path: str | Path,
    current_path: str | Path,
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Compare snapshots on identical queries, full qrels and candidate pools."""
    baseline_rows = load_labeled_jsonl(baseline_path)
    current_rows = load_labeled_jsonl(current_path)
    baseline_by_id = {row["query_id"]: row for row in baseline_rows}
    current_by_id = {row["query_id"]: row for row in current_rows}
    if baseline_by_id.keys() != current_by_id.keys():
        raise ValueError("baseline and current datasets must contain identical query_id values")
    for query_id, baseline in baseline_by_id.items():
        current = current_by_id[query_id]
        if baseline["doc_ids"] != current["doc_ids"]:
            raise ValueError(f"query {query_id!r}: candidate doc_id order differs")
        if baseline["relevance_judgments"] != current["relevance_judgments"]:
            raise ValueError(f"query {query_id!r}: relevance judgments differ")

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
