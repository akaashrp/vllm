"""Portable inference for exported StandardScaler + ReLU MLP regressors.

NPZ contains numeric arrays only. No sklearn/joblib/pickle is loaded by serving.
The caller applies the target inverse transform and deployment clipping.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np


class NumpyMLP:
    def __init__(self, model_dir: Path, metadata: Mapping, *, target: str,
                 feature_count: int):
        spec = metadata.get("mlp", {})
        if (spec.get("format_version") != 1 or spec.get("activation") != "relu"
                or spec.get("output_activation") != "identity"
                or spec.get("target") != target):
            raise ValueError("Invalid MLP format, activation or target")
        name = spec.get("file")
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("MLP file must be a local artifact filename")
        path = model_dir / name
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != spec.get("sha256"):
            raise ValueError("MLP artifact checksum mismatch")
        sizes = spec.get("layer_sizes")
        if (not isinstance(sizes, list) or len(sizes) < 2 or sizes[0] != feature_count
                or sizes[-1] != 1 or any(type(n) is not int or n <= 0 for n in sizes)):
            raise ValueError("Invalid MLP feature/layer dimensions")
        # Load the same bytes that were checksummed, rather than reopening a path.
        import io
        with np.load(io.BytesIO(content), allow_pickle=False) as arrays:
            expected = {"scaler_mean", "scaler_scale"}
            expected |= {f"{key}_{i}" for i in range(len(sizes)-1) for key in ("weight", "bias")}
            if set(arrays.files) != expected:
                raise ValueError("Unexpected MLP arrays")
            self.mean = self._array(arrays["scaler_mean"], (feature_count,))
            self.scale = self._array(arrays["scaler_scale"], (feature_count,))
            if np.any(self.scale <= 0):
                raise ValueError("MLP scaler scale must be positive")
            self.layers = [(self._array(arrays[f"weight_{i}"], (a, b)),
                            self._array(arrays[f"bias_{i}"], (b,)))
                           for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]

    @staticmethod
    def _array(value, shape):
        if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError("Invalid MLP array shape, dtype or values")
        value = np.array(value, dtype=np.float64, copy=True)
        value.setflags(write=False)
        return value

    def predict(self, features):
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.mean) or not np.isfinite(values).all():
            raise ValueError("Invalid MLP input features")
        values = (values - self.mean) / self.scale
        with np.errstate(over="raise", invalid="raise"):
            for i, (weight, bias) in enumerate(self.layers):
                values = values @ weight + bias
                if i < len(self.layers)-1:
                    np.maximum(values, 0, out=values)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite MLP prediction")
        return values[:, 0]
