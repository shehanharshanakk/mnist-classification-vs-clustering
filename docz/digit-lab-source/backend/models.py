import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np

from .advanced_svm import deskew_centre, hog_features
from .cnn_ensemble import CnnEnsembleAdapter, CnnRuntimeUnavailable, check_cnn_runtime

logger = logging.getLogger(__name__)


class Adapter(Protocol):
    name: str

    def predict(self, pixels: np.ndarray) -> dict: ...


def digit(value) -> int:
    label = int(value)
    if str(value) not in {str(label), f"{label}.0"} or not 0 <= label <= 9:
        raise ValueError("Model returned a label outside the digit contract.")
    return label


@dataclass
class SklearnAdapter:
    name: str
    model: object
    lock: Lock = field(default_factory=Lock)

    def features(self, pixels):
        return pixels.reshape((1, 784), order="C")

    def predict(self, pixels):
        batch = self.features(pixels)
        with self.lock:
            label = digit(self.model.predict(batch)[0])
            result = {"model": self.name, "digit": label}
            if callable(getattr(self.model, "predict_proba", None)):
                index = next(i for i, value in enumerate(self.model.classes_) if digit(value) == label)
                score = float(self.model.predict_proba(batch)[0, index])
                if np.isfinite(score) and 0 <= score <= 1:
                    result["score"] = {"value": score, "label": "Model probability estimate"}
        return result


@dataclass
class HogPcaAdapter:
    name: str
    model: object
    mean: np.ndarray
    components: np.ndarray
    hog_settings: dict
    scale: float | None = None
    score_label: str | None = None
    include_distribution: bool = False
    lock: Lock = field(default_factory=Lock)

    def features(self, pixels, trace=None):
        projected = project_hog_pca(pixels, self.mean, self.components, self.hog_settings, trace)
        return projected if self.scale is None else projected / self.scale

    def predict(self, pixels):
        batch = self.features(pixels)
        with self.lock:
            if self.score_label is None:
                return {"model": self.name, "digit": digit(self.model.predict(batch)[0])}
            estimates = self.model.predict_proba(batch)[0]
            index = int(np.argmax(estimates))
            result = {
                "model": self.name,
                "digit": digit(self.model.classes_[index]),
                "score": {"value": float(estimates[index]), "label": self.score_label},
            }
            if self.include_distribution:
                result["distribution"] = [
                    {"digit": digit(label), "probability": float(probability)}
                    for label, probability in zip(self.model.classes_, estimates, strict=True)
                ]
            return result


@dataclass
class QdaClassifier:
    classes: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    log_priors: np.ndarray
    log_determinants: np.ndarray

    def decision_function(self, batch):
        differences = batch[:, None, :] - self.means
        solved = np.linalg.solve(self.covariances, differences[..., None])[..., 0]
        quadratic = np.sum(differences * solved, axis=-1)
        return self.log_priors - 0.5 * self.log_determinants - 0.5 * quadratic

    def predict(self, batch):
        return self.classes[np.argmax(self.decision_function(batch), axis=1)]


@dataclass
class SoftmaxClassifier:
    classes_: np.ndarray
    weights: np.ndarray
    bias: np.ndarray

    def logits(self, batch):
        return batch @ self.weights + self.bias

    def predict_proba(self, batch):
        logits = self.logits(batch)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


def project_hog_pca(pixels, mean, components, settings, trace=None):
    hog = hog_features(deskew_centre(pixels), **settings, trace=trace)
    projected = (hog - mean).reshape(1, -1) @ components.T
    if trace is not None:
        trace["pca"] = projected
    return projected


def load_hog_pca(bundle, settings):
    mean = np.asarray(bundle["pca_mean"])
    components = np.asarray(bundle["pca_components"])
    if settings != {"cell": 4, "bins": 9, "block": 2}:
        raise ValueError("Unexpected HOG settings for this export.")
    if mean.shape != (1296,) or components.shape != (100, 1296):
        raise ValueError("Unexpected HOG/PCA dimensions for this export.")
    if not np.isfinite(mean).all() or not np.isfinite(components).all():
        raise ValueError("Invalid fitted PCA parameters.")
    return mean, components


def load_qda(name, path):
    with np.load(path, allow_pickle=False) as bundle:
        settings = {key: bundle[f"hog_{key}"].item() for key in ("cell", "bins", "block")}
        mean, components = load_hog_pca(bundle, settings)
        classes = bundle["classes"]
        if classes.shape != (10,) or sorted(digit(label) for label in classes) != list(range(10)):
            raise ValueError("Expected all ten QDA digit classes.")
        expected = {"means": (10, 100), "covariances": (10, 100, 100),
                    "log_priors": (10,), "log_determinants": (10,)}
        parameters = {}
        for key, shape in expected.items():
            values = bundle[key]
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid fitted QDA parameter: {key}")
            parameters[key] = values
    return HogPcaAdapter(name, QdaClassifier(classes, **parameters), mean, components, settings)


def load_softmax(name, path):
    with np.load(path, allow_pickle=False) as bundle:
        settings = {key: bundle[f"hog_{key}"].item() for key in ("cell", "bins", "block")}
        mean, components = load_hog_pca(bundle, settings)
        classes = bundle["classes"]
        weights, bias = bundle["weights"], bundle["bias"]
        scale = float(bundle["scale"].item())
        if classes.shape != (10,) or sorted(digit(label) for label in classes) != list(range(10)):
            raise ValueError("Expected all ten Softmax digit classes.")
        if weights.shape != (100, 10) or bias.shape != (10,):
            raise ValueError("Unexpected Softmax weight or bias dimensions.")
        if not np.isfinite(weights).all() or not np.isfinite(bias).all() or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid fitted Softmax weights, bias, or scale.")
    return HogPcaAdapter(
        name, SoftmaxClassifier(classes, weights, bias), mean, components, settings,
        scale=scale, score_label="Model probability estimate (calibration unverified)",
        include_distribution=True,
    )


@dataclass
class NumpyMlpClassifier:
    classes_: np.ndarray
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray

    def predict_proba(self, batch):
        hidden = np.maximum(batch @ self.W1 + self.b1, 0.0)
        logits = hidden @ self.W2 + self.b2
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


class NumpyMlpAdapter(HogPcaAdapter):
    def features(self, pixels, trace=None):
        # The notebook converts normalized pixels to float64 before deskew.
        return super().features(np.asarray(pixels, dtype=np.float64), trace)


def load_numpy_mlp(name, path, preprocessing_path, metadata_path):
    info = json.loads(metadata_path.read_text(encoding="utf-8"))
    classes = np.asarray(info["class_order"])
    if classes.shape != (10,) or sorted(digit(label) for label in classes) != list(range(10)):
        raise ValueError("Expected all ten MLP classes in output-column order.")
    if info["feature_dimension"] != 100 or info["hyperparameters"]["hidden"] != 256:
        raise ValueError("Unexpected MLP feature or hidden dimensions.")
    settings = {"cell": 4, "bins": 9, "block": 2}
    with np.load(preprocessing_path, allow_pickle=False) as bundle:
        mean, components = load_hog_pca(bundle, settings)
        scale = float(bundle["scale"].item())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid fitted MLP scale.")
    parameters = {}
    with np.load(path, allow_pickle=False) as bundle:
        for key, shape in {"W1": (100, 256), "b1": (256,), "W2": (256, 10), "b2": (10,)}.items():
            values = bundle[key]
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid fitted MLP parameter: {key}")
            parameters[key] = values
    return NumpyMlpAdapter(
        name, NumpyMlpClassifier(classes, **parameters), mean, components, settings,
        scale=scale, score_label="Model probability estimate (calibration unverified)",
        include_distribution=True,
    )


@dataclass
class LdaClassifier:
    classes: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray

    def decision_scores(self, batch):
        return batch @ self.coef + self.intercept

    def predict(self, batch):
        return self.classes[self.decision_scores(batch).argmax(axis=1)]


class LdaAdapter(HogPcaAdapter):
    def features(self, pixels, trace=None):
        return super().features(np.asarray(pixels, dtype=np.float64), trace)


def load_lda(name, path, preprocessing_path):
    settings = {"cell": 4, "bins": 9, "block": 2}
    with np.load(preprocessing_path, allow_pickle=False) as bundle:
        mean, components = load_hog_pca(bundle, settings)
    with np.load(path, allow_pickle=False) as bundle:
        classes, coef, intercept = bundle["classes"], bundle["coef"], bundle["intercept"]
        if classes.shape != (10,) or sorted(digit(label) for label in classes) != list(range(10)):
            raise ValueError("Expected all ten LDA digit classes in output-column order.")
        if coef.shape != (100, 10) or intercept.shape != (10,):
            raise ValueError("Unexpected LDA coefficient or intercept dimensions.")
        if not np.isfinite(coef).all() or not np.isfinite(intercept).all():
            raise ValueError("Invalid fitted LDA coefficients or intercept.")
    return LdaAdapter(name, LdaClassifier(classes, coef, intercept), mean, components, settings)


@dataclass
class GaussianNaiveBayesClassifier:
    classes: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    log_priors: np.ndarray

    def log_joint(self, batch):
        delta = batch[:, None, :] - self.means
        terms = np.log(2 * np.pi * self.variances) + delta ** 2 / self.variances
        return self.log_priors - 0.5 * terms.sum(axis=-1)

    @staticmethod
    def probabilities(scores):
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)


class GaussianNaiveBayesAdapter(HogPcaAdapter):
    def features(self, pixels, trace=None):
        return super().features(np.asarray(pixels, dtype=np.float64), trace)

    def predict(self, pixels):
        scores = self.model.log_joint(self.features(pixels))
        index = int(np.argmax(scores[0]))
        probabilities = self.model.probabilities(scores)[0]
        return {
            "model": self.name,
            "digit": digit(self.model.classes[index]),
            "score": {"value": float(probabilities[index]), "label": "Model probability estimate (calibration unverified)"},
            "distribution": [
                {"digit": digit(label), "probability": float(probability)}
                for label, probability in zip(self.model.classes, probabilities, strict=True)
            ],
        }


def load_gaussian_naive_bayes(name, path, preprocessing_path):
    settings = {"cell": 4, "bins": 9, "block": 2}
    with np.load(preprocessing_path, allow_pickle=False) as bundle:
        mean, components = load_hog_pca(bundle, settings)
    with np.load(path, allow_pickle=False) as bundle:
        classes = bundle["classes"]
        if classes.shape != (10,) or sorted(digit(label) for label in classes) != list(range(10)):
            raise ValueError("Expected all ten Gaussian Naive Bayes digit classes in output-column order.")
        means, variances, log_priors = bundle["mean"], bundle["var"], bundle["log_prior"]
        if means.shape != (10, 100) or variances.shape != (10, 100) or log_priors.shape != (10,):
            raise ValueError("Unexpected Gaussian Naive Bayes parameter dimensions.")
        if not all(np.isfinite(array).all() for array in (means, variances, log_priors)) or np.any(variances <= 0):
            raise ValueError("Invalid Gaussian Naive Bayes means, smoothed variances, or log priors.")
    model = GaussianNaiveBayesClassifier(classes, means, variances, log_priors)
    return GaussianNaiveBayesAdapter(name, model, mean, components, settings)


@dataclass
class NearestCentroidAdapter:
    name: str
    classes: np.ndarray
    centroids: np.ndarray

    def features(self, pixels, trace=None):
        normalized = np.asarray(pixels, dtype=np.float64)
        return hog_features(deskew_centre(normalized), cell=4, bins=9, block=2, trace=trace).reshape(1, 1296)

    def distances(self, features):
        squared = (
            (features ** 2).sum(axis=1)[:, None]
            + (self.centroids ** 2).sum(axis=1)[None, :]
            - 2.0 * features @ self.centroids.T
        )
        return np.sqrt(np.maximum(squared, 0.0))

    def predict(self, pixels):
        distances = self.distances(self.features(pixels))[0]
        index = int(np.argmin(distances))
        return {
            "model": self.name,
            "digit": digit(self.classes[index]),
            "class_distances": [
                {"digit": digit(label), "distance": float(distance)}
                for label, distance in zip(self.classes, distances, strict=True)
            ],
        }


def load_nearest_centroid(name, path):
    with np.load(path, allow_pickle=False) as bundle:
        classes, centroids = bundle["classes"], bundle["centroids"]
        if classes.shape != (10,) or sorted(digit(label) for label in classes) != list(range(10)):
            raise ValueError("Expected all ten Nearest Centroid digit classes in centroid row order.")
        if centroids.shape != (10, 1296) or not np.isfinite(centroids).all():
            raise ValueError("Expected ten finite centroids with 1,296 HOG features each.")
    return NearestCentroidAdapter(name, classes, centroids)


@dataclass
class DecisionTreeClassifier:
    classes_: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    counts: np.ndarray
    max_depth: int

    def leaf_indices(self, batch):
        nodes = np.zeros(len(batch), dtype=int)
        rows = np.arange(len(batch))
        for _ in range(self.max_depth):
            feature = self.feature[nodes]
            active = feature >= 0
            if not active.any():
                break
            go_left = batch[rows, np.maximum(feature, 0)] <= self.threshold[nodes]
            nodes = np.where(active, np.where(go_left, self.left[nodes], self.right[nodes]), nodes)
        return nodes

    def predict_proba(self, batch):
        counts = self.counts[self.leaf_indices(batch)].astype(float)
        return counts / counts.sum(axis=1, keepdims=True)


class DecisionTreeAdapter(HogPcaAdapter):
    def features(self, pixels, trace=None):
        return super().features(np.asarray(pixels, dtype=np.float64), trace)


def load_decision_tree(name, path, preprocessing_path):
    settings = {"cell": 4, "bins": 9, "block": 2}
    with np.load(preprocessing_path, allow_pickle=False) as bundle:
        mean, components = load_hog_pca(bundle, settings)
    with np.load(path, allow_pickle=False) as bundle:
        classes = bundle["classes"]
        if classes.shape != (10,) or sorted(digit(label) for label in classes) != list(range(10)):
            raise ValueError("Expected all ten Decision Tree classes in leaf column order.")
        feature, depth = bundle["feature"], bundle["depth"]
        threshold, left, right = bundle["threshold"], bundle["left"], bundle["right"]
        counts, depth_limit = bundle["counts"], bundle["max_depth"]
    n_nodes = feature.size
    node_arrays = (feature, depth, threshold, left, right)
    if not n_nodes or any(array.shape != (n_nodes,) for array in node_arrays) or counts.shape != (n_nodes, 10):
        raise ValueError("Invalid Decision Tree node dimensions.")
    if depth_limit.shape != () or not all(
        np.issubdtype(array.dtype, np.integer) for array in (feature, depth, left, right, counts, depth_limit)
    ):
        raise ValueError("Expected integer tree indices, counts, and depths.")
    max_depth = int(depth_limit.item())
    active = feature >= 0
    if (
        depth[0] != 0 or np.any(depth < 0) or np.any(depth > max_depth)
        or np.any(depth[active] >= max_depth) or np.any(feature[active] >= components.shape[0])
        or not np.isfinite(threshold).all() or np.any(counts < 0) or not np.all(counts[~active].any(axis=1))
    ):
        raise ValueError("Invalid Decision Tree split or leaf data.")
    children = np.concatenate((left[active], right[active]))
    if (
        np.any(children <= 0) or np.any(children >= n_nodes)
        or not np.all(np.bincount(children, minlength=n_nodes)[1:] == 1)
        or not np.array_equal(depth[children], np.tile(depth[active] + 1, 2))
    ):
        raise ValueError("Invalid Decision Tree child links.")
    model = DecisionTreeClassifier(classes, feature, threshold, left, right, counts, max_depth)
    return DecisionTreeAdapter(
        name, model, mean, components, settings,
        score_label="Uncalibrated leaf class estimate", include_distribution=True,
    )


class ScaledSklearnHogPcaAdapter(HogPcaAdapter):
    def features(self, pixels, trace=None):
        return super().features(np.asarray(pixels, dtype=np.float64), trace)


def load_feature_knn(name, path, preprocessing_path):
    import joblib
    from sklearn.neighbors import KNeighborsClassifier

    settings = {"cell": 4, "bins": 9, "block": 2}
    with np.load(preprocessing_path, allow_pickle=False) as bundle:
        mean, components = load_hog_pca(bundle, settings)
        scale = float(bundle["scale"].item())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid fitted k-NN feature scale.")
    model = joblib.load(path)
    if not isinstance(model, KNeighborsClassifier) or getattr(model, "n_features_in_", None) != 100:
        raise ValueError("Expected a fitted k-NN with 100 input features.")
    if (model.n_neighbors, model.metric, model.weights) != (4, "euclidean", "distance"):
        raise ValueError("Unexpected fitted k-NN distance or voting configuration.")
    if not np.array_equal(model.classes_, np.arange(10)):
        raise ValueError("Expected ten fitted k-NN classes in digit order.")
    return ScaledSklearnHogPcaAdapter(
        name, model, mean, components, settings, scale=scale,
        score_label="Model probability estimate (calibration unverified)", include_distribution=True,
    )


def load_gradient_boosting(name, path, preprocessing_path):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.validation import check_is_fitted

    settings = {"cell": 4, "bins": 9, "block": 2}
    with np.load(preprocessing_path, allow_pickle=False) as bundle:
        mean, components = load_hog_pca(bundle, settings)
        scale = float(bundle["scale"].item())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid fitted Histogram Gradient Boosting feature scale.")
    model = joblib.load(path)
    if not isinstance(model, HistGradientBoostingClassifier):
        raise ValueError("Expected a fitted HistGradientBoostingClassifier.")
    check_is_fitted(model, ("n_features_in_", "classes_", "n_iter_"))
    if model.n_features_in_ != components.shape[0] or not np.array_equal(model.classes_, np.arange(10)):
        raise ValueError("Expected 100 input features and ten fitted classes in digit order.")
    return ScaledSklearnHogPcaAdapter(
        name, model, mean, components, settings, scale=scale,
        score_label="Model probability estimate (calibration unverified)", include_distribution=True,
    )


@dataclass
class KerasAdapter:
    name: str
    model: object
    classes: list[int]
    input_shape: tuple
    output_kind: str
    lock: Lock = field(default_factory=Lock)

    def predict(self, pixels):
        with self.lock:
            values = np.asarray(self.model(pixels.reshape(self.input_shape), training=False))
        if values.shape != (1, len(self.classes)) or not np.isfinite(values).all():
            raise ValueError("Unexpected Keras model output.")
        index = int(np.argmax(values[0]))
        result = {"model": self.name, "digit": self.classes[index]}
        if self.output_kind == "softmax":
            if np.any(values < 0) or np.any(values > 1) or not np.isclose(values.sum(), 1, atol=1e-4):
                raise ValueError("Declared softmax output does not sum to one.")
            result["score"] = {"value": float(values[0, index]), "label": "Softmax score"}
        return result


def resolve_artifact(root, artifact):
    path = (root / artifact).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Artifact must be an existing file inside the models directory.")
    return path


def load_adapter(entry, root: Path) -> Adapter:
    name = entry["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Model name must be nonempty.")
    if entry["input_contract"] != "mnist28-white-ink-float01-v1":
        raise ValueError("Model must declare the exported input contract.")
    if entry["kind"] == "cnn_ensemble":
        paths = tuple(resolve_artifact(root, artifact) for artifact in entry["artifacts"])
        classes = tuple(digit(label) for label in entry["classes"])
        if len(paths) != 3 or len(set(paths)) != 3 or sorted(classes) != list(range(10)):
            raise ValueError("CNN Ensemble requires three distinct archives and all ten digit classes.")
        check_cnn_runtime()
        return CnnEnsembleAdapter(name, paths, classes)
    path = resolve_artifact(root, entry["artifact"])
    if entry["kind"] == "sklearn":
        import joblib

        model = joblib.load(path)
        if not callable(getattr(model, "predict", None)):
            raise ValueError("Expected a fitted predictor.")
        if getattr(model, "n_features_in_", 784) != 784:
            raise ValueError("Pipeline must accept 784 raw pixels before fitted transforms.")
        return SklearnAdapter(name, model)
    if entry["kind"] == "qda":
        return load_qda(name, path)
    if entry["kind"] == "softmax":
        return load_softmax(name, path)
    if entry["kind"] == "mlp_numpy":
        return load_numpy_mlp(name, path, path.with_name("pca_scale.npz"), path.with_name("model_info.json"))
    if entry["kind"] == "lda":
        return load_lda(name, path, path.with_name("pca_scale.npz"))
    if entry["kind"] == "gaussian_naive_bayes":
        return load_gaussian_naive_bayes(name, path, path.with_name("pca_scale.npz"))
    if entry["kind"] == "nearest_centroid":
        return load_nearest_centroid(name, path)
    if entry["kind"] == "decision_tree":
        return load_decision_tree(name, path, path.with_name("pca_scale.npz"))
    if entry["kind"] == "knn_hog_pca":
        return load_feature_knn(name, path, path.with_name("pca_scale.npz"))
    if entry["kind"] == "gradient_boosting":
        return load_gradient_boosting(name, path, path.with_name("pca_scale.npz"))
    if entry["kind"] in {"advanced_svm", "random_forest"}:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC

        is_svm = entry["kind"] == "advanced_svm"
        bundle = joblib.load(path)
        model = bundle["model"]
        settings = bundle["hog_settings"]
        mean, components = load_hog_pca(bundle, settings)
        model_type = SVC if is_svm else RandomForestClassifier
        if not isinstance(model, model_type) or getattr(model, "n_features_in_", None) != 100 or bundle["feature_count"] != 100:
            raise ValueError(f"Expected a fitted {model_type.__name__} with 100 input features.")
        scale = float(bundle["scale"]) if is_svm else None
        if scale is not None and (not np.isfinite(scale) or scale <= 0):
            raise ValueError("Invalid fitted SVM scale.")
        return HogPcaAdapter(
            name, model, mean, components, settings, scale=scale,
            score_label=None if is_svm else "Uncalibrated tree-vote estimate",
        )
    if entry["kind"] == "keras":
        from tensorflow import keras

        classes = [digit(value) for value in entry["classes"]]
        if sorted(classes) != list(range(10)):
            raise ValueError("Supply all ten classes in output-column order.")
        layout = {"flat": (1, 784), "nhwc": (1, 28, 28, 1)}[entry["layout"]]
        output_kind = entry["output"]
        if output_kind not in {"logits", "softmax"}:
            raise ValueError("Declare logits or softmax output.")
        model = keras.models.load_model(path, compile=False, safe_mode=True)
        if tuple(model.input_shape[1:]) != layout[1:] or tuple(model.output_shape[1:]) != (10,):
            raise ValueError("Model shape does not match the manifest.")
        return KerasAdapter(name, model, classes, layout, output_kind)
    raise ValueError("Unknown model kind.")


def load_registry(root: Path) -> list[Adapter]:
    manifest = root / "registry.json"
    if not manifest.is_file():
        return []
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Model registry must be a JSON array.")
    adapters = []
    for entry in entries:
        try:
            adapter = load_adapter(entry, root.resolve())
            if any(existing.name == adapter.name for existing in adapters):
                raise ValueError("Duplicate model name.")
            adapters.append(adapter)
        except CnnRuntimeUnavailable as exc:
            logger.warning("Skipping CNN Ensemble. %s", exc)
        except Exception:
            logger.exception("Could not load model entry %r", entry)
    return adapters
