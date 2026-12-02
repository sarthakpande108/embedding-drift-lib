import pickle
from pathlib import Path

import numpy as np
import pytest

from embedding_drift_lib.math.projector import DriftProjector


def _write_marker(path):
    Path(path).write_text("pickle executed", encoding="utf-8")


class _PicklePayload:
    def __init__(self, marker_path):
        self.marker_path = marker_path

    def __reduce__(self):
        return (_write_marker, (self.marker_path,))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_archive_round_trip_preserves_projection(tmp_path, dtype):
    reference = np.random.default_rng(21).normal(size=(25, 4)).astype(dtype)
    projector = DriftProjector(n_components=3).fit(reference)
    path = tmp_path / "projector.npz"

    projector.save(path)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == DriftProjector._ARCHIVE_KEYS

    restored = DriftProjector.load(path)
    assert restored.info == projector.info
    np.testing.assert_allclose(
        restored.project(reference),
        projector.project(reference),
        rtol=1e-6,
        atol=1e-7,
    )


def test_save_rejects_an_unfitted_projector(tmp_path):
    with pytest.raises(RuntimeError, match="Call fit"):
        DriftProjector().save(tmp_path / "unfitted.npz")


def test_load_rejects_legacy_pickle_without_executing_it(tmp_path):
    marker = tmp_path / "pickle-executed.txt"
    legacy_path = tmp_path / "legacy-projector.pkl"
    with legacy_path.open("wb") as handle:
        pickle.dump(_PicklePayload(str(marker)), handle)

    with pytest.raises(ValueError, match="allow_unsafe_pickle=True"):
        DriftProjector.load(legacy_path)

    assert not marker.exists()


def test_load_rejects_incomplete_numpy_archive(tmp_path):
    path = tmp_path / "incomplete.npz"
    np.savez_compressed(
        path,
        metadata_json=np.frombuffer(b"{}", dtype=np.uint8),
    )

    with pytest.raises(ValueError, match="missing or unexpected"):
        DriftProjector.load(path)


def test_load_requires_boolean_unsafe_pickle_opt_in(tmp_path):
    with pytest.raises(TypeError, match="must be a boolean"):
        DriftProjector.load(tmp_path / "unused", allow_unsafe_pickle="yes")


def test_failed_atomic_replace_preserves_previous_archive(tmp_path, monkeypatch):
    baseline = np.random.default_rng(31).normal(size=(20, 4))
    replacement = np.random.default_rng(32).normal(size=(20, 4))
    path = tmp_path / "projector.npz"

    original = DriftProjector(n_components=2).fit(baseline)
    original.save(path)
    original_bytes = path.read_bytes()
    expected_projection = original.project(baseline)

    candidate = DriftProjector(n_components=2).fit(replacement)

    def fail_replace(_source, _destination):
        raise OSError("simulated atomic replacement failure")

    monkeypatch.setattr(
        "embedding_drift_lib.math.projector.os.replace",
        fail_replace,
    )
    with pytest.raises(OSError, match="simulated atomic replacement failure"):
        candidate.save(path)

    assert path.read_bytes() == original_bytes
    restored = DriftProjector.load(path)
    np.testing.assert_allclose(restored.project(baseline), expected_projection)
    assert list(tmp_path.glob(".projector.npz.*.tmp")) == []
