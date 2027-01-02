# embedding-drift-lib

[![Python tests](https://github.com/sarthakpande108/embedding-drift-lib/actions/workflows/tests.yml/badge.svg)](https://github.com/sarthakpande108/embedding-drift-lib/actions/workflows/tests.yml)
[![PyPI version](https://img.shields.io/pypi/v/embedding-drift-lib)](https://pypi.org/project/embedding-drift-lib/)
[![Python versions](https://img.shields.io/pypi/pyversions/embedding-drift-lib)](https://pypi.org/project/embedding-drift-lib/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Detect when your RAG vector index silently drifts from reality.**

A Python library for monitoring changes between a reference embedding distribution and live query embeddings. It combines distribution-level statistics, semantic coverage signals and bounded background sampling to help RAG teams investigate model changes, query shifts and stale corpora.

No hosted monitoring service, API key or database is required. The library's runtime dependencies are NumPy, scikit-learn and SciPy.

## Why use it?

Embedding pipelines can degrade without throwing errors. A model update, changing user questions or an aging knowledge base can shift the vectors your retrieval system sees.

This library helps you:

- Compare a reference snapshot with current query embeddings.
- Detect distribution changes using Maximum Mean Discrepancy (MMD).
- Inspect per-dimension Wasserstein movement after projection.
- Identify query coverage gaps that a distribution metric alone may miss.
- Sample embedding traffic with bounded memory and adaptive sampling.
- Run analysis asynchronously without changing the response returned by the wrapped embedding provider.
- Persist a fitted projector in a versioned NumPy archive without enabling pickle by default.

## Install

```bash
pip install embedding-drift-lib
```

## Quick start

```python
import numpy as np
from embedding_drift_lib import DriftAnalyser, DriftConfig

# Each array contains embedding vectors with the same dimension.
reference_vectors = np.random.default_rng(7).normal(size=(500, 384))
current_vectors = np.random.default_rng(8).normal(size=(500, 384))

analyser = DriftAnalyser(DriftConfig(index_name="support-rag"))
report = analyser.analyse(reference_vectors, current_vectors)

print(report.drift_type)       # none | mild | significant | severe
print(report.mmd_score)
print(report.primary_cause)    # model_drift | query_shift | data_staleness
print(report.recommendation)
```

The example uses synthetic vectors for illustration. For production monitoring, build a representative baseline from your index and compare it with appropriately sampled live query embeddings.

## Monitor an embedding call

`DriftMonitor` can wrap an async embedding function and collect sampled vectors in the background.

```python
from embedding_drift_lib import DriftMonitor, DriftConfig
from openai import AsyncOpenAI

client = AsyncOpenAI()
monitor = DriftMonitor(DriftConfig(index_name="support-rag"))

# Create a baseline snapshot from your existing index vectors.
await monitor.create_snapshot(index_vectors, label="v1-baseline")

# Wrap the embedding call.
embed = monitor.wrap(client.embeddings.create)

# Continue using the embedding call as usual.
response = await embed(
    model="text-embedding-3-small",
    input=["How do I reset my password?"],
)

report = monitor.last_report
```

Install and configure your embedding provider SDK separately. The wrapper is best-effort: it returns the provider response unchanged even when auxiliary monitoring fails.

## What it detects

| Signal | What it can indicate | Example |
|---|---|---|
| MMD + concentrated Wasserstein movement | Possible model drift | Embedding model behavior changes |
| Coverage gap with low MMD | Possible query shift | Users ask about topics missing from the index |
| MMD + diffuse Wasserstein movement | Possible data staleness | The corpus no longer represents current information |

These are diagnostic heuristics, not guaranteed root-cause attribution. Validate alerts against your corpus, model versions and real retrieval outcomes.

## How it works

```text
RAG application
  query -> embedding -> vector search -> LLM -> answer
     |
     v
DriftMonitor
  - samples embedding vectors
  - keeps a bounded recent-query buffer
  - coalesces background analysis triggers
     |
     v
DriftAnalyser
  - PCA projection
  - MMD distribution comparison
  - per-dimension Wasserstein diagnostics
  - query coverage gap
  - permutation significance test
     |
     v
DriftReport
  - drift severity
  - likely diagnostic category
  - recommended investigation
```

## Configuration

```python
from embedding_drift_lib import DriftConfig

config = DriftConfig(
    index_name="support-rag",
    pca_components=50,
    n_permutations=200,
    sample_rate=0.05,
    elevated_sample_rate=0.30,
    analysis_batch_size=200,
    max_query_buffer_size=2000,
    mmd_mild_threshold=0.02,
    mmd_significant_threshold=0.08,
    mmd_severe_threshold=0.20,
    coverage_gap_alert_threshold=0.15,
    snapshot_dir="./snapshots",
    random_state=42,
)
```

The values above illustrate the configuration surface; thresholds should be validated against representative data for your application. Set `sample_rate=1.0` when testing with small batches so every returned embedding vector is eligible for capture.

The sampler supports reproducible seeded cluster initialization. When a baseline is missing or analysis fails, the recent-query buffer remains bounded; oldest samples are evicted only when capacity is reached. Inspect `dropped_query_vector_count`, `invalid_query_vector_count`, `sampler_error_count` and `capture_error_count` to understand skipped or dropped data.

## Projector persistence and safety

`DriftProjector.save()` writes a versioned NumPy archive containing numeric PCA arrays and JSON metadata. `DriftProjector.load()` uses `allow_pickle=False`, so loading a projector does not execute Python objects.

Legacy pickle files from earlier versions can be migrated with `DriftProjector.load(path, allow_unsafe_pickle=True)` followed by `save()` to a new archive. Pickle loading can execute arbitrary code; use that opt-in only for files from a trusted source.

## Statistical approach

- **MMD:** non-parametric distribution comparison using an RBF kernel and median-heuristic bandwidth.
- **Wasserstein distance:** per projected dimension; concentration helps distinguish localized from diffuse movement.
- **Coverage gap:** fraction of query vectors whose best cosine similarity to an indexed document is below the configured threshold.
- **Permutation test:** estimates a null distribution by shuffling sample labels. Statistical significance depends on the selected permutation count and test configuration.

A drift alert is evidence to investigate, not proof that retrieval quality has declined. Pair monitoring with retrieval-quality metrics, labeled evaluations and human review.

## Benchmarks

Run the reproducible synthetic benchmark:

```bash
python benchmarks/benchmark_synthetic.py
```

It reports false-positive rate on same-distribution samples, detection rate on a controlled mean-shift alternative, balanced accuracy and median analysis time. Runtime depends on hardware, BLAS, Python and dependency versions; benchmark results should be interpreted in that context.

## Development

```bash
python -m pip install -e ".[dev]"
pytest
```

Please include deterministic tests for statistical behavior, sampling, failure handling and supported Python versions with pull requests.

## Contributing

Issues and pull requests are welcome. Contributions that improve statistical validity, reproducibility, bounded resource use, concurrency safety, documentation and real-world evaluation are especially useful.

## Author

**Sarthak Pande** — [GitHub](https://github.com/sarthakpande108)

## License

MIT


## Reproducible benchmark suite

The benchmark suite measures how the analyser behaves under controlled,
repeatable distribution changes:

- **Null / unchanged:** estimates the empirical false-positive rate.
- **Mean shift:** measures detection power at two shift magnitudes.
- **Scale shift:** measures detection power when population variance changes.

Run it from the repository root:

```bash
python benchmarks/benchmark_suite.py \
  --replicates 30 \
  --samples 96 \
  --dimensions 16 \
  --permutations 99 \
  --json-output benchmark-results.json
```

Each case reports the detection rate with a 95% Wilson score interval,
median and p95 analysis latency. The JSON output also records the seed,
parameters and runtime environment. Reusing the same seed and parameters
reproduces the generated populations and statistical outcomes; timings will
vary by machine and system load.

The GitHub Actions benchmark workflow runs a smaller smoke configuration on
relevant pull requests and uploads its Markdown and JSON output as an artifact.
Its small replicate count is intended for regression visibility, not for
making precise statistical claims.

**Scope and limitations:** these are synthetic Gaussian scenarios. They do
not establish performance on production RAG traffic, detect every kind of
drift, measure detection delay, or prove retrieval-quality degradation.
Use representative, time-separated production samples and retrieval
evaluation metrics before choosing alert thresholds.


## Retrieval-quality evaluation

Embedding-distribution drift is not the same as retrieval failure. Pair drift
signals with labeled retrieval evaluations when relevance judgments are
available. The library exposes macro Recall@k, MRR@k and nDCG@k:

```python
from embedding_drift_lib.evaluation import retrieval_metrics

metrics = retrieval_metrics(
    similarity_matrix=query_document_scores,  # shape: queries x documents
    relevance_matrix=relevance_labels,        # same shape; binary or graded
    k=5,
)
```

A deterministic, synthetic RAG-style example is available:

```bash
python benchmarks/rag_retrieval_quality.py
```

It compares retrieval metrics before and after shifting a portion of query
traffic into a topic absent from the fixed corpus. The fixture is intended
to demonstrate metric behavior and evaluation wiring, not to represent a
real embedding model, customer dataset or production-quality result. For
operational evaluation, use relevance labels and query/document embeddings
from your own time-separated dataset.

## Evaluate a public BEIR-style labeled retrieval set

The JSONL evaluator expects full relevance judgments separately from the
retrieved candidate pool. This matters for Recall@k: relevant documents that
were not retrieved must remain in the denominator. The format is:

```json
{"query_id":"q-001","query_embedding":[0.12,0.34],"relevance_judgments":{"doc-a":2,"doc-b":1},"candidates":[{"doc_id":"doc-a","embedding":[0.11,0.31]},{"doc_id":"doc-c","embedding":[0.72,0.08]}]}
```

This structure maps cleanly to BEIR's corpus, queries and qrels files. BEIR
SciFact is a compact public starting point (test split: 300 queries and about
5K corpus documents). See the [BEIR dataset list](https://github.com/beir-cellar/beir/wiki/Datasets-available)
and [SciFact dataset card](https://huggingface.co/datasets/BeIR/scifact-qrels).
You must generate query/document embeddings and candidate rankings using the
retriever under test, then export each query with its complete qrels and
retrieved candidate IDs/embeddings. The evaluator does not download datasets
or choose an embedding model for you.

Run the comparison:

```bash
python benchmarks/evaluate_labeled_dataset.py \
  --baseline baseline.jsonl \
  --current current.jsonl \
  --k 5 \
  --output retrieval-comparison.json
```

Both snapshots must use identical query IDs, candidate IDs/order and full
relevance judgments. Only embeddings may change. This makes the measured
metric delta attributable to the embedding/retrieval snapshot rather than
a changed evaluation set.


## Unified evaluation suite

Run the controlled drift benchmark and produce one machine-readable report:

```bash
python -m benchmarks.run_eval_suite \
  --replicates 12 --samples 64 --dimensions 12 \
  --permutations 49 --seed 20270102 \
  --output eval-suite-results.json
```

The report keeps two evaluation dimensions separate:

- **Embedding drift:** empirical null detection rate and power for predefined mean/scale shifts, with Wilson intervals and latency summaries.
- **Retrieval quality (optional):** Recall@k, MRR@k and nDCG@k baseline/current deltas on identical queries, complete qrels and candidate IDs/order.

To include a labeled retrieval comparison, supply both exported JSONL snapshots:

```bash
python -m benchmarks.run_eval_suite \
  --baseline baseline.jsonl --current current.jsonl --k 10 \
  --output complete-eval-report.json
```

The report fingerprints both retrieval files with SHA-256 and records Python, NumPy and platform metadata. It deliberately does not combine drift significance and retrieval quality into a single score. Synthetic drift smoke tests do not replace a time-separated evaluation on your own model and representative relevance labels. Public BEIR/SciFact qrels can supply relevance judgments, but a retriever must still generate the query/document embeddings and candidate pool being tested.
