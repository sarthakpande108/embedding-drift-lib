"""
PCA projector — reduces embedding vectors before computing drift metrics.

Why PCA and not UMAP/t-SNE?
  - PCA is deterministic. Same input → same output every time.
  - PCA is fast (milliseconds for 2000 vectors).
  - PCA is invertible — you can reason about what changed in the original space.
"""

from __future__ import annotations

import json
import os
import pickle
import tempfile
import zipfile

import numpy as np
from sklearn.decomposition import PCA


def _as_finite_matrix(vectors: np.ndarray, name: str) -> np.ndarray:
    """Convert array-like input and reject non-numeric or non-finite matrices."""
    try:
        matrix = np.asarray(vectors)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a numeric 2D array") from exc

    if matrix.ndim != 2:
        raise ValueError(f"{name} must be 2D: (n_samples, embedding_dim)")
    if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix):
        raise ValueError(f"{name} must contain real numeric values")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


class DriftProjector:
    """Wraps sklearn PCA with validation and non-executable persistence."""

    _FORMAT_VERSION = 1
    _ARRAY_KEYS = (
        "components",
        "mean",
        "explained_variance",
        "explained_variance_ratio",
        "singular_values",
    )
    _ARCHIVE_KEYS = frozenset(("metadata_json", *_ARRAY_KEYS))

    def __init__(self, n_components: int = 50):
        if (
            isinstance(n_components, (bool, np.bool_))
            or not isinstance(n_components, (int, np.integer))
            or n_components <= 0
        ):
            raise ValueError("n_components must be a positive integer")

        self.n_components = int(n_components)
        self.pca = PCA(n_components=self.n_components, random_state=42)
        self.fitted = False
        self.reference_dim: int | None = None
        self.explained_variance_ratio: float | None = None

    def fit(self, reference_vectors: np.ndarray) -> DriftProjector:
        """
        Fit on a finite reference snapshot.

        PCA requires at least two observations and cannot produce more
        components than either the number of observations or input features.
        """
        reference_vectors = _as_finite_matrix(reference_vectors, "reference_vectors")
        n_samples, n_features = reference_vectors.shape
        if n_samples < 2:
            raise ValueError("reference_vectors must contain at least two samples")
        if n_features == 0:
            raise ValueError("reference_vectors must contain at least one feature")

        effective_components = min(self.n_components, n_samples, n_features)
        candidate = PCA(n_components=effective_components, random_state=42)
        candidate.fit(reference_vectors)

        # Publish the new estimator only after fitting succeeds. A failed refit
        # must not leave a previously usable projector partially mutated.
        self.pca = candidate
        self.fitted = True
        self.reference_dim = n_features
        self.explained_variance_ratio = float(candidate.explained_variance_ratio_.sum())
        return self

    def project(self, vectors: np.ndarray) -> np.ndarray:
        """
        Project vectors into the PCA space fitted on reference.

        Args:
            vectors: Shape (n_samples, embedding_dim).
        """
        if not self.fitted:
            raise RuntimeError("Call fit() with reference vectors before projecting.")

        vectors = _as_finite_matrix(vectors, "vectors")
        if vectors.shape[0] == 0:
            raise ValueError("vectors must contain at least one sample")
        if vectors.shape[1] != self.reference_dim:
            raise ValueError(
                f"Embedding dim mismatch: projector was fit on dim={self.reference_dim}, "
                f"got dim={vectors.shape[1]}. Did you change embedding models?"
            )

        return self.pca.transform(vectors)

    def save(self, path: str) -> None:
        """
        Persist fitted PCA state in a versioned NumPy archive.

        The archive contains numeric arrays and JSON metadata only; it does not
        use Python pickle or execute code when loaded.
        """
        if not self.fitted:
            raise RuntimeError("Call fit() before saving the projector.")

        path = os.fspath(path)
        dir_name = os.path.dirname(os.path.abspath(path))
        os.makedirs(dir_name, exist_ok=True)

        metadata = {
            "format_version": self._FORMAT_VERSION,
            "n_components": self.n_components,
            "effective_n_components": int(self.pca.n_components_),
            "reference_dim": int(self.reference_dim),
            "n_samples": int(self.pca.n_samples_),
            "whiten": bool(self.pca.whiten),
            "noise_variance": float(self.pca.noise_variance_),
        }
        metadata_json = np.frombuffer(
            json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode("utf-8"),
            dtype=np.uint8,
        )
        arrays = {
            "components": self.pca.components_,
            "mean": self.pca.mean_,
            "explained_variance": self.pca.explained_variance_,
            "explained_variance_ratio": self.pca.explained_variance_ratio_,
            "singular_values": self.pca.singular_values_,
        }
        for name, array in arrays.items():
            if not np.issubdtype(array.dtype, np.floating):
                raise ValueError(f"PCA {name} must contain floating-point values")
            if np.isinf(array).any() or (
                name != "explained_variance_ratio" and not np.isfinite(array).all()
            ):
                raise ValueError(f"PCA {name} contains non-finite values")

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=dir_name,
                prefix=f".{os.path.basename(path)}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = handle.name
                np.savez_compressed(handle, metadata_json=metadata_json, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
            temp_path = None
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    @classmethod
    def load(cls, path: str, *, allow_unsafe_pickle: bool = False) -> DriftProjector:
        """
        Load a safe NumPy archive.

        Legacy pickle files are accepted only when allow_unsafe_pickle=True.
        Pickle can execute arbitrary code; enable this only for trusted files.
        """
        if not isinstance(allow_unsafe_pickle, bool):
            raise TypeError("allow_unsafe_pickle must be a boolean")

        try:
            return cls._load_numpy_archive(path)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            EOFError,
            UnicodeDecodeError,
            zipfile.BadZipFile,
        ) as exc:
            if not allow_unsafe_pickle:
                raise ValueError(
                    f"Invalid or unsupported projector archive: {exc}. "
                    "Legacy pickle files require allow_unsafe_pickle=True and must be trusted."
                ) from exc
            return cls._load_legacy_pickle(path)

    @classmethod
    def _load_numpy_archive(cls, path: str) -> DriftProjector:
        loaded = np.load(path, allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ValueError("projector file must be a NumPy archive")

        with loaded as archive:
            if set(archive.files) != cls._ARCHIVE_KEYS:
                raise ValueError("projector archive has missing or unexpected entries")

            metadata_array = archive["metadata_json"]
            if metadata_array.dtype != np.uint8 or metadata_array.ndim != 1:
                raise ValueError("projector metadata must be a UTF-8 byte array")
            metadata = json.loads(metadata_array.tobytes().decode("utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("projector metadata must be an object")

            version = metadata.get("format_version")
            if isinstance(version, bool) or version != cls._FORMAT_VERSION:
                raise ValueError("unsupported projector archive version")

            def positive_int(name: str) -> int:
                value = metadata.get(name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"invalid projector metadata field: {name}")
                return value

            requested_components = positive_int("n_components")
            effective_components = positive_int("effective_n_components")
            reference_dim = positive_int("reference_dim")
            n_samples = positive_int("n_samples")
            if n_samples < 2:
                raise ValueError("projector archive must contain at least two fitted samples")
            if effective_components != min(requested_components, n_samples, reference_dim):
                raise ValueError("inconsistent PCA component counts")
            if not isinstance(metadata.get("whiten"), bool):
                raise ValueError("invalid projector whitening metadata")

            noise_variance = metadata.get("noise_variance")
            if isinstance(noise_variance, bool) or not isinstance(noise_variance, (int, float)):
                raise ValueError("invalid projector noise variance")
            if not np.isfinite(noise_variance) or noise_variance < 0:
                raise ValueError("invalid projector noise variance")

            arrays = {}
            for key in cls._ARRAY_KEYS:
                array = np.array(archive[key], copy=True)
                if array.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                    raise ValueError(f"projector {key} must contain float32 or float64 values")
                if np.isinf(array).any() or (
                    key != "explained_variance_ratio" and not np.isfinite(array).all()
                ):
                    raise ValueError(f"projector {key} contains non-finite values")
                arrays[key] = array

        expected_shapes = {
            "components": (effective_components, reference_dim),
            "mean": (reference_dim,),
            "explained_variance": (effective_components,),
            "explained_variance_ratio": (effective_components,),
            "singular_values": (effective_components,),
        }
        for key, shape in expected_shapes.items():
            if arrays[key].shape != shape:
                raise ValueError(f"projector {key} has an invalid shape")

        projector = cls(n_components=requested_components)
        pca = PCA(
            n_components=effective_components,
            whiten=metadata["whiten"],
            random_state=42,
        )
        pca.components_ = arrays["components"]
        pca.mean_ = arrays["mean"]
        pca.explained_variance_ = arrays["explained_variance"]
        pca.explained_variance_ratio_ = arrays["explained_variance_ratio"]
        pca.singular_values_ = arrays["singular_values"]
        pca.n_components_ = effective_components
        pca.n_features_in_ = reference_dim
        pca.n_samples_ = n_samples
        pca.noise_variance_ = float(noise_variance)

        projector.pca = pca
        projector.fitted = True
        projector.reference_dim = reference_dim
        projector.explained_variance_ratio = float(arrays["explained_variance_ratio"].sum())
        return projector

    @classmethod
    def _load_legacy_pickle(cls, path: str) -> DriftProjector:
        # Deliberately isolated behind an explicit unsafe opt-in for migration.
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        if not isinstance(data, dict) or not isinstance(data.get("pca"), PCA):
            raise ValueError("invalid legacy projector pickle")
        if not isinstance(data.get("fitted"), bool):
            raise ValueError("invalid legacy projector fitted flag")

        projector = cls(n_components=data["n_components"])
        projector.pca = data["pca"]
        projector.fitted = data["fitted"]
        projector.reference_dim = data["reference_dim"]
        projector.explained_variance_ratio = data["explained_variance_ratio"]
        return projector

    @property
    def info(self) -> dict:
        return {
            "n_components": self.n_components,
            "effective_n_components": (
                int(self.pca.n_components_) if self.fitted else None
            ),
            "reference_dim": self.reference_dim,
            "fitted": self.fitted,
            "explained_variance_ratio": self.explained_variance_ratio,
        }
