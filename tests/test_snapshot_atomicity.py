from types import SimpleNamespace

import numpy as np
import pytest

from embedding_drift_lib.config import DriftConfig
from embedding_drift_lib.monitor import DriftMonitor
from embedding_drift_lib.storage.snapshots import SnapshotManager


def test_invalid_snapshot_does_not_replace_active_snapshot(tmp_path):
    manager = SnapshotManager(str(tmp_path))
    baseline = np.arange(12, dtype=np.float32).reshape(4, 3)
    baseline_id = manager.create(baseline)

    invalid_matrices = [
        np.array([1.0, 2.0]),
        np.ones((1, 3)),
        np.empty((2, 0)),
        np.array([[1.0, np.nan], [2.0, 3.0]]),
        np.array([[1.0 + 2.0j], [3.0 + 4.0j]]),
        np.array([[1e100], [2e100]], dtype=np.float64),
        np.array([["1", "2"], ["3", "4"]]),
    ]
    for invalid in invalid_matrices:
        with pytest.raises(ValueError):
            manager.create(invalid)
        np.testing.assert_array_equal(manager.load_latest(), baseline)
        active = [item for item in manager.list_snapshots() if item["active"]]
        assert [item["id"] for item in active] == [baseline_id]


def test_failed_new_metadata_write_preserves_previous_active_snapshot(tmp_path, monkeypatch):
    manager = SnapshotManager(str(tmp_path))
    baseline = np.arange(8, dtype=np.float32).reshape(4, 2)
    baseline_id = manager.create(baseline)
    original_save_meta = manager._save_meta

    def fail_new_active(snapshot_id, meta):
        if snapshot_id != baseline_id and meta.get("active"):
            raise OSError("simulated metadata write failure")
        original_save_meta(snapshot_id, meta)

    monkeypatch.setattr(manager, "_save_meta", fail_new_active)
    with pytest.raises(OSError, match="simulated"):
        manager.create(np.full((4, 2), 99.0, dtype=np.float32))

    np.testing.assert_array_equal(manager.load_latest(), baseline)
    assert manager._load_meta(baseline_id)["active"] is True
    assert sorted(path.name for path in tmp_path.glob("*.npy")) == [f"{baseline_id}.npy"]


def test_load_latest_uses_creation_time_if_multiple_snapshots_are_active(tmp_path, monkeypatch):
    ids = iter(["f" * 32, "0" * 32])
    monkeypatch.setattr(
        "embedding_drift_lib.storage.snapshots.uuid.uuid4",
        lambda: SimpleNamespace(hex=next(ids)),
    )
    manager = SnapshotManager(str(tmp_path))
    older = np.full((4, 2), 1.0, dtype=np.float32)
    newer = np.full((4, 2), 2.0, dtype=np.float32)
    older_id = manager.create(older)
    newer_id = manager.create(newer)

    # Simulate an interrupted cleanup that left the older metadata active.
    older_meta = manager._load_meta(older_id)
    older_meta["active"] = True
    manager._save_meta(older_id, older_meta)

    # The newer snapshot has a lexicographically smaller random ID.
    np.testing.assert_array_equal(manager.load_latest(), newer)
    assert manager._load_meta(newer_id)["active"] is True


@pytest.mark.asyncio
async def test_failed_candidate_sampler_does_not_replace_existing_baseline(tmp_path, monkeypatch):
    config = DriftConfig(
        index_name="snapshot-atomicity-test",
        pca_components=2,
        analysis_batch_size=2,
        max_query_buffer_size=8,
        reservoir_size=8,
        n_clusters=2,
        snapshot_dir=str(tmp_path),
    )
    monitor = DriftMonitor(config)
    baseline = np.random.default_rng(11).normal(size=(12, 3)).astype(np.float32)
    replacement = np.random.default_rng(12).normal(size=(12, 3)).astype(np.float32)

    baseline_id = await monitor.create_snapshot(baseline, label="working-baseline")
    previous_projection = monitor.analyser.projector.project(baseline)
    previous_sampler = monitor.sampler

    import sklearn.cluster

    def fail_clustering(*args, **kwargs):
        raise RuntimeError("simulated clustering failure")

    monkeypatch.setattr(sklearn.cluster, "MiniBatchKMeans", fail_clustering)
    with pytest.raises(RuntimeError, match="simulated clustering failure"):
        await monitor.create_snapshot(replacement, label="failed-replacement")

    assert monitor.snapshot_manager.list_snapshots()[0]["id"] == baseline_id
    np.testing.assert_array_equal(monitor.snapshot_manager.load_latest(), baseline)
    np.testing.assert_allclose(
        monitor.analyser.projector.project(baseline), previous_projection
    )
    assert monitor.sampler is previous_sampler
