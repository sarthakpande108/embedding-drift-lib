# embedding-drift-lib

**Detect when your RAG vector index silently drifts from reality.**

Python library with three runtime dependencies: `numpy`, `scikit-learn`, and `scipy`. It requires no hosted service, API key, or database.

## Install

```bash
pip install embedding-drift-lib
```

## Quick Start

```python
from embedding_drift_lib import DriftAnalyser, DriftConfig
import numpy as np

config   = DriftConfig(index_name="my-rag")
analyser = DriftAnalyser(config)

# Pass your index vectors and recent query vectors
report = analyser.analyse(reference_vectors, current_vectors)

print(report.drift_type)       # "none" | "mild" | "significant" | "severe"
print(report.mmd_score)        # 0.0 = identical, > 0.20 = severe drift
print(report.primary_cause)    # "model_drift" | "query_shift" | "data_staleness"
print(report.recommendation)   # human-readable action to take
```

## Wrap Your Embedding Function (Zero-Touch Monitoring)

```python
from embedding_drift_lib import DriftMonitor, DriftConfig
from openai import AsyncOpenAI

client  = AsyncOpenAI()
monitor = DriftMonitor(DriftConfig(index_name="my-rag"))

# Create baseline from your existing index (run once)
await monitor.create_snapshot(index_vectors, label="v1-baseline")

# Wrap your embed call — your RAG code does not change
embed = monitor.wrap(client.embeddings.create)

# Use normally — drift analysis runs in the background automatically
response = await embed(model="text-embedding-3-small", input=["user query"])

# Check anytime
report = monitor.last_report
```

## What It Detects

| Drift Type | Signal | Example |
|---|---|---|
| **Model drift** | High MMD + concentrated Wasserstein | OpenAI silently updates model weights |
| **Query shift** | High coverage gap + low MMD | Users ask about a new topic your corpus never covered |
| **Data staleness** | High MMD + diffuse Wasserstein | Corpus ages relative to current user queries |

## Configuration

```python
config = DriftConfig(
    index_name                   = "my-rag",
    pca_components               = 50,      # reduce embedding dims before MMD
    n_permutations               = 200,     # permutation test iterations
    sample_rate                  = 0.05,    # sample 5% of queries (default)
    elevated_sample_rate         = 0.30,    # 30% when drift suspected
    analysis_batch_size          = 200,     # analyse every N queries
    max_query_buffer_size        = 2000,    # bounded recent-query window
    mmd_mild_threshold           = 0.02,
    mmd_significant_threshold    = 0.08,
    mmd_severe_threshold         = 0.20,
    coverage_gap_alert_threshold = 0.15,    # alert when 15%+ queries uncovered
    snapshot_dir                 = "./snapshots",
)
```

The monitor retains only the most recent `max_query_buffer_size` sampled vectors. When the buffer is full, the oldest vectors are evicted; `monitor.dropped_query_vector_count` exposes the cumulative number of evictions. This keeps memory bounded if a baseline has not yet been created or analysis repeatedly fails. Background triggers are coalesced, and missing baselines do not cause repeated analysis tasks. `force_analysis()` can analyze a partial batch, and failed analyses leave their batch buffered for retry until normal oldest-first eviction is needed. The wrapper is best-effort: it returns the provider response unchanged even when monitoring fails. Sampled vectors that are malformed, non-finite, empty, or incompatible with the fitted baseline dimension are skipped and counted by `monitor.invalid_query_vector_count`; vectors captured before the first baseline is created are checked against that baseline and incompatible ones are discarded. Failures in the auxiliary stratified sampler are counted by `monitor.sampler_error_count` without interrupting the embedding call; unexpected capture failures are logged and counted by `monitor.capture_error_count`.

> [!TIP]
> **Tip for Local Testing:** By default, the library only monitors 5% of queries (`sample_rate = 0.05`) to protect production performance. If you are testing the library locally with a small dataset or manual queries, set `sample_rate = 1.0` in your `DriftConfig` to ensure 100% of your test queries are captured! Sampling is decided independently for each embedding vector returned by the wrapped call, including batched responses; it is not an all-or-none decision per API request.

## How It Works

```
Your RAG App
    |
    | query -> embed() -> vector search -> LLM -> answer
    v
DriftMonitor wrapper (transparent)
    |
    +-- Samples 5% of embedding calls (adaptive: 30% when drift suspected)
    |
    +-- Every 200 samples, runs DriftAnalyser:
    |       1. PCA projection      1536-dim -> 50-dim
    |       2. MMD^2               primary drift metric
    |       3. Wasserstein         which semantic directions shifted
    |       4. Coverage gap        query shift detection
    |       5. Permutation test    200 shuffles, p < 0.05
    |
    +-- Classifies: none / mild / significant / severe
    +-- Diagnoses:  model_drift / query_shift / data_staleness
    +-- Returns DriftReport
```

## Projector persistence

`DriftProjector.save()` writes a versioned NumPy archive containing numeric PCA arrays and JSON metadata. `DriftProjector.load()` uses `allow_pickle=False`, so loading a projector does not execute Python objects. Legacy pickle files created by earlier versions can be migrated with `DriftProjector.load(path, allow_unsafe_pickle=True)` followed by `save()` to a new archive. Pickle loading can execute arbitrary code; use that opt-in only for files from a trusted source.

## The Math

**MMD (Maximum Mean Discrepancy)** — non-parametric test measuring distance between two distributions without assuming any shape. Uses RBF kernel with median heuristic bandwidth.

**Wasserstein distance** — computed per PCA dimension. Concentration ratio (max/mean) distinguishes sudden model swap (high concentration) from gradual data staleness (diffuse).

**Coverage gap** — fraction of queries whose best cosine similarity to any index document falls below threshold. Catches query shift that MMD misses.

**Permutation test** — 200 label shuffles build a null distribution. Observed MMD must exceed the 95th percentile of the null to be reported as statistically significant.

## Benchmarks

Run the reproducible synthetic benchmark locally:

```bash
python benchmarks/benchmark_synthetic.py
```

The benchmark reports the false-positive rate on same-distribution samples, detection rate on a controlled mean-shift alternative, balanced accuracy, and median end-to-end analysis time. Results are generated on the executing machine because latency depends on CPU, BLAS, Python, and dependency versions; the pull-request benchmark workflow publishes the measured table in its Actions summary rather than embedding hardware-specific numbers as universal claims.

| Synthetic case | Statistical measure | Runtime |
|---|---|---|
| Same distribution (null) | False-positive rate | Median analysis time, measured per run |
| Mean shift (+1.0 standard deviation) | Detection rate | Median analysis time, measured per run |
| Combined | Balanced accuracy | Reported by benchmark script |

## Author

**Sarthak Pande** — [GitHub](https://github.com/sarthakpande108)

## License

MIT
