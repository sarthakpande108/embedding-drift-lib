"""Controlled RAG retrieval-quality benchmark; no model or provider required.

The corpus contains six FAQ-like topic groups. Vectors are synthetic and
deterministic: this isolates ranking-metric behavior and demonstrates how
out-of-domain query shift can hurt retrieval, not real model performance.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from embedding_drift_lib.evaluation import retrieval_metrics


TOPICS = (
    "account access and password reset",
    "billing invoices and payment methods",
    "shipment tracking and delivery",
    "returns refunds and exchanges",
    "subscription plans and cancellation",
    "technical troubleshooting and support",
)


def build_fixture(seed: int = 20261230, queries_per_topic: int = 20):
    rng = np.random.default_rng(seed)
    dimension = len(TOPICS) * 4
    topic_centres = np.zeros((len(TOPICS), dimension))
    for topic in range(len(TOPICS)):
        topic_centres[topic, topic * 4:(topic + 1) * 4] = 1.0

    document_vectors = []
    document_topics = []
    for topic, _ in enumerate(TOPICS):
        for _ in range(8):
            document_vectors.append(topic_centres[topic] + rng.normal(0, 0.08, dimension))
            document_topics.append(topic)
    query_vectors = []
    query_topics = []
    for topic in range(len(TOPICS)):
        for _ in range(queries_per_topic):
            query_vectors.append(topic_centres[topic] + rng.normal(0, 0.10, dimension))
            query_topics.append(topic)

    documents = np.asarray(document_vectors)
    queries = np.asarray(query_vectors)
    labels = np.asarray(document_topics)
    qlabels = np.asarray(query_topics)
    relevance = (qlabels[:, None] == labels[None, :]).astype(float)
    return documents, queries, relevance, topic_centres


def main():
    documents, queries, relevance, topic_centres = build_fixture()
    baseline_scores = queries @ documents.T

    # Shift 25% of query traffic into a new topic absent from the indexed corpus.
    shifted = queries.copy()
    shifted_rows = np.arange(len(queries)) % 4 == 0
    rng = np.random.default_rng(20261231)
    new_topic = rng.normal(0, 1, queries.shape[1])
    new_topic /= np.linalg.norm(new_topic)
    shifted[shifted_rows] = new_topic + rng.normal(0, 0.10, (shifted_rows.sum(), queries.shape[1]))
    shifted_scores = shifted @ documents.T

    baseline = retrieval_metrics(baseline_scores, relevance, k=5)
    current = retrieval_metrics(shifted_scores, relevance, k=5)
    report = {
        "fixture": {
            "topics": list(TOPICS),
            "documents": int(len(documents)),
            "queries": int(len(queries)),
            "embedding_dimension": int(documents.shape[1]),
            "shifted_query_fraction": float(shifted_rows.mean()),
            "seed": 20261230,
        },
        "baseline": baseline,
        "after_out_of_domain_query_shift": current,
        "delta": {key: current[key] - baseline[key] for key in baseline if key.startswith(("recall@", "mrr@", "ndcg@"))},
        "limitations": [
            "Synthetic vectors and hand-authored topic relevance; not a real embedding model or customer dataset.",
            "The shifted queries have no relevant documents in this fixed corpus by construction.",
            "Use a labeled, time-separated evaluation set and your production embedding model for operational conclusions.",
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
