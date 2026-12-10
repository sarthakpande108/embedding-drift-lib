"""
DriftMonitor — main entry point.

Wraps any async embedding function and runs drift analysis in the background.
No external services required — no Supabase, no alerts, no API keys.
"""

import asyncio
import functools
import logging
from asyncio import create_task, current_task
from collections import deque
from typing import Callable, Optional
import numpy as np

from .config import DriftConfig
from .analyser import DriftAnalyser, DriftReport
from .math.projector import DriftProjector
from .sampler import StratifiedReservoirSampler, AdaptiveSamplingScheduler
from .storage.snapshots import SnapshotManager, validate_snapshot_vectors

logger = logging.getLogger("embedding_drift_lib")


class DriftMonitor:
    """
    Wraps your embedding function to silently monitor for drift.

    Example:
        from openai import AsyncOpenAI
        from embedding_drift_lib import DriftMonitor, DriftConfig

        client = AsyncOpenAI()
        monitor = DriftMonitor(DriftConfig(index_name="my-index"))

        embed = monitor.wrap(client.embeddings.create)
        await monitor.create_snapshot(my_index_vectors, label="v1-baseline")

        # Use embed() normally — drift analysis runs automatically
        response = await embed(model="text-embedding-3-small", input=["my query"])

        # Check results anytime
        report = monitor.last_report
    """

    def __init__(self, config: DriftConfig):
        self.config = config
        self.analyser = DriftAnalyser(config)
        self.sampler = StratifiedReservoirSampler(
            reservoir_size=config.reservoir_size,
            n_clusters=config.n_clusters,
        )
        self.scheduler = AdaptiveSamplingScheduler(
            baseline_rate=config.sample_rate,
            elevated_rate=config.elevated_sample_rate,
            mmd_warning_threshold=config.mmd_mild_threshold,
        )
        self.snapshot_manager = SnapshotManager(config.snapshot_dir)
        # Keep a recent, bounded window even if no baseline exists or analysis fails.
        # deque drops the oldest observation when the configured capacity is reached.
        self._query_buffer: deque[np.ndarray] = deque(maxlen=config.max_query_buffer_size)
        self._dropped_query_vector_count = 0
        self._invalid_query_vector_count = 0
        self._sampler_error_count = 0
        self._capture_error_count = 0
        self._snapshot_available: Optional[bool] = None
        self._analysis_task = None
        self._analysis_running = False
        # Serialize baseline replacement with analysis while CPU-heavy work runs off-loop.
        self._analysis_lock = asyncio.Lock()
        self._last_report: Optional[DriftReport] = None

    # ── Public API ─────────────────────────────────────────────────────────

    def wrap(self, embed_fn: Callable) -> Callable:
        """
        Wrap any async embedding function. Fully transparent — returns
        the original response unchanged.

        Supports OpenAI/Azure OpenAI client format:
            client.embeddings.create(model=..., input=...)
        """
        @functools.wraps(embed_fn)
        async def wrapped(*args, **kwargs):
            response = await embed_fn(*args, **kwargs)
            try:
                for vec in self._extract_vectors(response):
                    # Sample each returned embedding independently. A batched API
                    # response must not turn the sampling decision into all-or-none.
                    if not self.scheduler.should_sample():
                        continue
                    try:
                        sample = np.asarray(vec, dtype=np.float32)
                        if sample.ndim != 1 or sample.size == 0:
                            raise ValueError("expected a non-empty 1D embedding vector")
                        if not np.isfinite(sample).all():
                            raise ValueError("embedding vector contains non-finite values")
                        projector = getattr(self.analyser, "projector", None)
                        expected_dim = getattr(projector, "reference_dim", None)
                        if expected_dim is not None and sample.shape[0] != expected_dim:
                            raise ValueError(
                                f"embedding dimension mismatch: expected {expected_dim}, "
                                f"got {sample.shape[0]}"
                            )
                    except (TypeError, ValueError, OverflowError) as exc:
                        self._invalid_query_vector_count += 1
                        logger.warning("Skipping invalid sampled embedding vector: %s", exc)
                        continue

                    sample = sample.copy()
                    # The reservoir is auxiliary to the recent analysis window.
                    # A sampler failure must not break the caller's successful
                    # embedding request or prevent the valid vector being buffered.
                    if self.sampler.cluster_model is not None:
                        try:
                            self.sampler.add(sample)
                        except Exception:
                            self._sampler_error_count += 1
                            logger.exception(
                                "Stratified reservoir sampler failed; retaining vector "
                                "in the recent analysis window."
                            )

                    if len(self._query_buffer) == self._query_buffer.maxlen:
                        self._dropped_query_vector_count += 1
                    self._query_buffer.append(sample)

                if len(self._query_buffer) >= self.config.analysis_batch_size:
                    self._schedule_analysis()
            except Exception:
                # Monitoring is best-effort and must never turn a successful
                # provider response into an application-level embedding failure.
                self._capture_error_count += 1
                logger.exception(
                    "Embedding drift capture failed; returning the original response unchanged."
                )
            return response
        return wrapped

    async def create_snapshot(self, vectors: np.ndarray, label: str = "baseline") -> str:
        """
        Create a reference snapshot from your current index vectors.

        Call once at setup, and again after any deliberate re-indexing.
        Never call this automatically in response to detected drift.

        Returns:
            Snapshot ID (8-char hex)
        """
        async with self._analysis_lock:
            vectors = validate_snapshot_vectors(vectors)

            # Fit candidate state before publishing the new persistent baseline.
            # A failed PCA or clustering fit must not deactivate a working snapshot
            # or replace the in-memory projector/sampler.
            candidate_projector = DriftProjector(n_components=self.config.pca_components)
            candidate_projector.fit(vectors)
            candidate_sampler = StratifiedReservoirSampler(
                reservoir_size=self.config.reservoir_size,
                n_clusters=self.config.n_clusters,
            )
            candidate_sampler.fit_clusters(vectors)

            snapshot_id = self.snapshot_manager.create(vectors, label)
            self.analyser.projector = candidate_projector
            self.sampler = candidate_sampler

            # Calls may have been captured before the first baseline existed.
            # Discard samples that cannot be projected in the newly fitted space.
            expected_dim = self.analyser.projector.reference_dim
            compatible = [
                sample for sample in self._query_buffer
                if sample.ndim == 1
                and sample.shape[0] == expected_dim
                and np.isfinite(sample).all()
            ]
            dropped = len(self._query_buffer) - len(compatible)
            if dropped:
                self._invalid_query_vector_count += dropped
                self._query_buffer.clear()
                self._query_buffer.extend(compatible)

            self._snapshot_available = True
            if len(self._query_buffer) >= self.config.analysis_batch_size:
                self._schedule_analysis()
            logger.info(f"Snapshot created: {snapshot_id} ({len(vectors)} vectors, label='{label}')")
            return snapshot_id

    async def force_analysis(self) -> Optional[DriftReport]:
        """Manually analyze one batch, even when it is smaller than analysis_batch_size."""
        return await self._run_analysis(force=True)

    @property
    def last_report(self) -> Optional[DriftReport]:
        return self._last_report

    @property
    def current_sample_size(self) -> int:
        return len(self._query_buffer)

    @property
    def dropped_query_vector_count(self) -> int:
        """Total sampled vectors evicted because the recent-query buffer was full."""
        return self._dropped_query_vector_count

    @property
    def invalid_query_vector_count(self) -> int:
        """Total sampled vectors skipped because they were malformed or incompatible."""
        return self._invalid_query_vector_count

    @property
    def sampler_error_count(self) -> int:
        """Total auxiliary reservoir-sampler failures; valid vectors remain buffered."""
        return self._sampler_error_count

    @property
    def capture_error_count(self) -> int:
        """Total unexpected monitoring errors isolated from successful embedding calls."""
        return self._capture_error_count

    # ── Internal ───────────────────────────────────────────────────────────

    def _schedule_analysis(self) -> None:
        """Coalesce triggers into at most one pending background analysis task."""
        if self._snapshot_available is False:
            return
        if self._analysis_task is not None and not self._analysis_task.done():
            return
        self._analysis_task = create_task(self._run_analysis())

    async def _run_analysis(self, force: bool = False) -> Optional[DriftReport]:
        # A forced run may flush a partial batch, but it must never overlap another run.
        if self._analysis_running:
            return None

        buffered = len(self._query_buffer)
        if buffered == 0:
            logger.debug("No sampled query vectors are available for analysis.")
            return None
        if buffered < self.config.analysis_batch_size and not force:
            logger.debug(
                f"Buffer too small ({buffered} vectors, "
                f"need {self.config.analysis_batch_size})."
            )
            return None
        if self._snapshot_available is False:
            return None

        batch_size = min(buffered, self.config.analysis_batch_size)
        self._analysis_running = True
        analysis_succeeded = False
        try:
            async with self._analysis_lock:
                reference = self.snapshot_manager.load_latest()
                if reference is None:
                    self._snapshot_available = False
                    logger.warning("No reference snapshot. Call create_snapshot() first.")
                    return None
                self._snapshot_available = True

                # Peek first and only remove after successful analysis. A failed analysis
                # therefore remains retryable instead of silently discarding its sample.
                batch_vectors = list(self._query_buffer)[:batch_size]
                current = np.asarray(batch_vectors, dtype=np.float32)
                # Cancelling an asyncio task does not stop its worker thread. Shield the
                # thread task and keep this lock held until the worker has actually exited;
                # otherwise create_snapshot() could replace the projector mid-analysis.
                analysis_task = create_task(
                    asyncio.to_thread(self.analyser.analyse, reference, current)
                )
                try:
                    report = await asyncio.shield(analysis_task)
                except asyncio.CancelledError:
                    # A second cancellation must not release the lock while the thread
                    # is still using the analyser. Drain cancellation until it finishes.
                    while not analysis_task.done():
                        try:
                            await asyncio.shield(analysis_task)
                        except asyncio.CancelledError:
                            continue
                        except Exception:
                            break
                    if analysis_task.done() and not analysis_task.cancelled():
                        try:
                            analysis_task.result()
                        except Exception:
                            logger.exception("Worker analysis failed while cancellation was pending.")
                    raise
                self.scheduler.update(report.mmd_score)
                # New vectors may arrive while analysis runs in a worker thread.
                # Remove only the exact objects included in this batch; fixed-count
                # popleft() could otherwise discard newer vectors after deque eviction.
                analysed_ids = {id(vector) for vector in batch_vectors}
                self._query_buffer = deque(
                    (vector for vector in self._query_buffer if id(vector) not in analysed_ids),
                    maxlen=self.config.max_query_buffer_size,
                )
                self._last_report = report
                analysis_succeeded = True

                logger.info(
                    f"[{self.config.index_name}] drift={report.drift_type} "
                    f"mmd={report.mmd_score:.4f} p={report.mmd_p_value:.3f} "
                    f"coverage_gap={report.coverage_gap_rate:.2%}"
                )
                return report

        except Exception as e:
            logger.error(f"Analysis failed: {e}", exc_info=True)
            return None
        finally:
            self._analysis_running = False
            # A concurrent burst can leave one or more complete batches queued
            # while this task is waiting to run. Drain them without requiring a
            # later embedding request, but never spin on a failed analysis.
            if self._analysis_task is current_task():
                self._analysis_task = None
            if analysis_succeeded and len(self._query_buffer) >= self.config.analysis_batch_size:
                self._schedule_analysis()

    def _extract_vectors(self, response) -> list[np.ndarray]:
        """Extract embedding vectors from various response formats."""
        # Check numpy before hasattr("data") — np.ndarray has .data (buffer), not embeddings
        if isinstance(response, np.ndarray):
            return [response] if response.ndim == 1 else list(response)
        # OpenAI / Azure OpenAI response format
        if hasattr(response, "data"):
            return [np.array(item.embedding) for item in response.data]
        # Raw list
        if isinstance(response, list):
            if response and isinstance(response[0], (int, float)):
                return [np.array(response)]
            return [np.array(v) for v in response]
        return []
