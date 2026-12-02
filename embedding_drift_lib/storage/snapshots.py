import datetime
import json
import logging
import os
import tempfile
import uuid

import numpy as np


logger = logging.getLogger(__name__)


def validate_snapshot_vectors(vectors: np.ndarray) -> np.ndarray:
    """Return a finite float32 baseline matrix suitable for PCA and persistence."""
    try:
        matrix = np.asarray(vectors)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("vectors must be a real numeric 2D matrix") from exc

    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2D matrix")
    if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix):
        raise ValueError("vectors must contain real numeric values")
    if matrix.shape[0] < 2:
        raise ValueError("vectors must contain at least two samples")
    if matrix.shape[1] < 1:
        raise ValueError("vectors must contain at least one feature")

    # Snapshots are stored as float32, so validate after conversion too: a
    # finite float64 value can overflow to infinity in the persisted dtype.
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = matrix.astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError("vectors must contain only finite float32 values")
    return matrix


class SnapshotManager:
    """
    Stores and retrieves reference vector snapshots as local .npy files.

    Rule: only update snapshots when you deliberately re-index.
    Never auto-update in response to detected drift — that erases the signal.
    """

    def __init__(self, snapshot_dir: str = "./snapshots"):
        self.snapshot_dir = snapshot_dir
        os.makedirs(snapshot_dir, exist_ok=True)

    def create(self, vectors: np.ndarray, label: str = "baseline") -> str:
        vectors = validate_snapshot_vectors(vectors)
        snapshot_id = uuid.uuid4().hex[:8]
        vector_path = self._vec_path(snapshot_id)
        temp_path = None

        try:
            # Write the array to a temporary file and publish it atomically.
            with tempfile.NamedTemporaryFile(
                dir=self.snapshot_dir,
                prefix=f".{snapshot_id}.",
                suffix=".npy",
                delete=False,
            ) as handle:
                temp_path = handle.name
                np.save(handle, vectors)
            os.replace(temp_path, vector_path)
            temp_path = None
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

        meta = {
            "id": snapshot_id,
            "label": label,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "n_vectors": len(vectors),
            "dim": vectors.shape[1],
            "active": True,
        }

        try:
            # Publish the new active snapshot before deactivating the old one.
            # If metadata publication fails, the previous baseline stays active.
            self._save_meta(snapshot_id, meta)
        except Exception:
            try:
                os.remove(vector_path)
            except OSError:
                pass
            raise

        # Cleanup is deliberately after activation. If a prior metadata file
        # cannot be updated, load_latest() still selects the newest active
        # snapshot by timestamp rather than an arbitrary random snapshot ID.
        for sid in self._list_ids():
            if sid == snapshot_id:
                continue
            try:
                previous = self._load_meta(sid)
            except (OSError, json.JSONDecodeError):
                logger.warning(
                    "Could not read older snapshot metadata for %s; leaving it untouched.",
                    sid,
                    exc_info=True,
                )
                continue
            if previous and previous.get("active"):
                previous["active"] = False
                try:
                    self._save_meta(sid, previous)
                except OSError:
                    logger.warning(
                        "Could not deactivate older snapshot %s; newest timestamp remains authoritative.",
                        sid,
                        exc_info=True,
                    )
        return snapshot_id

    def load_latest(self) -> np.ndarray | None:
        active = []
        for sid in self._list_ids():
            meta = self._load_meta(sid)
            path = self._vec_path(sid)
            if meta and meta.get("active") and os.path.exists(path):
                active.append((str(meta.get("timestamp") or ""), sid))

        for _, sid in sorted(active, reverse=True):
            return np.load(self._vec_path(sid), allow_pickle=False)
        return None

    def load(self, snapshot_id: str) -> np.ndarray | None:
        path = self._vec_path(snapshot_id)
        return np.load(path, allow_pickle=False) if os.path.exists(path) else None

    def list_snapshots(self) -> list[dict]:
        results = []
        for sid in self._list_ids():
            meta = self._load_meta(sid)
            if meta:
                results.append(meta)
        return sorted(results, key=lambda item: item["timestamp"], reverse=True)

    def _vec_path(self, sid: str) -> str:
        return os.path.join(self.snapshot_dir, f"{sid}.npy")

    def _meta_path(self, sid: str) -> str:
        return os.path.join(self.snapshot_dir, f"{sid}.json")

    def _list_ids(self) -> list[str]:
        return [filename[:-5] for filename in os.listdir(self.snapshot_dir) if filename.endswith(".json")]

    def _load_meta(self, sid: str) -> dict | None:
        path = self._meta_path(sid)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def _save_meta(self, sid: str, meta: dict) -> None:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.snapshot_dir,
                prefix=f".{sid}.",
                suffix=".json.tmp",
                delete=False,
            ) as handle:
                temp_path = handle.name
                json.dump(meta, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self._meta_path(sid))
            temp_path = None
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
