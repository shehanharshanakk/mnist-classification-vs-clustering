import logging
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock

import numpy as np


FRAMEWORK_VERSIONS = {"tensorflow": "2.21.0", "keras": "3.13.2"}


class CnnRuntimeUnavailable(ValueError):
    pass


def check_cnn_runtime():
    for package, expected in FRAMEWORK_VERSIONS.items():
        try:
            installed = version(package)
        except PackageNotFoundError as exc:
            raise CnnRuntimeUnavailable("Install the optional backend/requirements-cnn.txt environment.") from exc
        if installed != expected:
            raise CnnRuntimeUnavailable(f"Requires {package}=={expected}; found {installed}.")


def load_members(paths):
    import keras

    if keras.backend.backend() != "tensorflow":
        raise ValueError("CNN Ensemble requires the TensorFlow Keras backend.")
    members = tuple(keras.models.load_model(path, compile=False, safe_mode=True) for path in paths)
    for model in members:
        if (
            model.input_shape != (None, 28, 28, 1) or model.output_shape != (None, 10)
            or model.inputs[0].dtype != "float32" or model.layers[-1].activation is not keras.activations.softmax
        ):
            raise ValueError("Unexpected CNN member input or softmax output.")
    return members


@dataclass
class CnnEnsembleAdapter:
    name: str
    paths: tuple[Path, ...]
    classes: tuple[int, ...]
    _members: tuple | None = field(default=None, init=False, repr=False)
    _load_failed: bool = field(default=False, init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def _get_members(self):
        with self._lock:
            if self._load_failed:
                raise RuntimeError("CNN Ensemble initialization failed. Check the first error and restart the backend.")
            if self._members is None:
                try:
                    self._members = load_members(self.paths)
                except Exception:
                    self._load_failed = True
                    raise
                logging.getLogger("uvicorn.error").info("Initialized %d CNN Ensemble members.", len(self._members))
            return self._members

    def features(self, pixels):
        return np.asarray(pixels, dtype=np.float32).reshape(1, 28, 28, 1)

    def predict(self, pixels):
        batch = self.features(pixels)
        outputs = np.stack([np.asarray(model(batch, training=False)) for model in self._get_members()])
        if (
            outputs.shape != (3, 1, 10) or not np.isfinite(outputs).all()
            or np.any(outputs < 0) or np.any(outputs > 1)
            or not np.allclose(outputs.sum(axis=-1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("CNN members must return valid ten-class probability vectors.")
        probabilities = outputs.mean(axis=0)[0]
        index = int(np.argmax(probabilities))
        return {
            "model": self.name,
            "digit": self.classes[index],
            "score": {
                "value": float(probabilities[index]),
                "label": "Model probability estimate (calibration unverified)",
            },
            "distribution": [
                {"digit": label, "probability": float(probability)}
                for label, probability in zip(self.classes, probabilities, strict=True)
            ],
        }
