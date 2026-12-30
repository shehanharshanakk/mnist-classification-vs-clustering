from dataclasses import dataclass
import json

import numpy as np

from .models import load_hog_pca, project_hog_pca


@dataclass
class KMeans:
    centroids: np.ndarray
    mean: np.ndarray
    components: np.ndarray
    settings: dict
    cluster_sizes: np.ndarray
    inertia: float

    name = "k-Means"

    def metadata(self):
        return {"name": self.name, "n_clusters": len(self.centroids),
                "cluster_sizes": self.cluster_sizes.tolist(), "inertia": self.inertia}

    def features(self, pixels, trace=None):
        return project_hog_pca(pixels, self.mean, self.components, self.settings, trace)

    def distances(self, features):
        return np.linalg.norm(features[:, None, :] - self.centroids, axis=-1)

    def assign(self, pixels):
        distances = self.distances(self.features(pixels))[0]
        return int(np.argmin(distances)), distances.tolist()


def load_kmeans(path):
    with np.load(path, allow_pickle=False) as bundle:
        settings = {key: bundle[f"hog_{key}"].item() for key in ("cell", "bins", "block")}
        mean, components = load_hog_pca(bundle, settings)
        count = bundle["n_clusters"].item()
        centroids, sizes = bundle["centroids"], bundle["cluster_sizes"]
        inertia = float(bundle["inertia"].item())
        if count != 10 or centroids.shape != (count, 100) or not np.isfinite(centroids).all():
            raise ValueError("Invalid fitted k-Means centroids.")
        if sizes.shape != (count,) or not np.issubdtype(sizes.dtype, np.integer) or np.any(sizes < 0):
            raise ValueError("Invalid fitted k-Means cluster sizes.")
        if not np.isfinite(inertia) or inertia < 0:
            raise ValueError("Invalid fitted k-Means inertia.")
    return KMeans(centroids, mean, components, settings, sizes, inertia)


def load_labeled_counts(path, n_clusters):
    with np.load(path, allow_pickle=False) as bundle:
        counts = bundle["counts"]
    if counts.shape != (n_clusters, 10) or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
        raise ValueError("Expected nonnegative integer counts by cluster ID and digit.")
    return counts.tolist()


def summarize_labeled_cluster(counts):
    total = sum(counts)
    highest = max(counts)
    return {
        "validation_total": total,
        "count_per_dominant_digit": highest,
        "dominant_digits": [digit for digit, count in enumerate(counts) if count == highest] if total else [],
    }


@dataclass
class EvaluatedClusterer:
    model: object
    heldout_counts: list
    fit_subset: dict
    held_out: dict


@dataclass
class GaussianMixtureClusterer(EvaluatedClusterer):
    pca: object

    def features(self, pixels):
        return self.pca.transform(np.asarray(pixels, dtype=np.float32).reshape(1, 784))


    name = "GMM"
    assignment_field = "probabilities"
    shows_digit_composition = True

    def metadata(self):
        return {
            "name": self.name,
            "n_clusters": self.model.n_components,
            "fit_subset": self.fit_subset,
            "held_out": self.held_out,
        }

    def assign(self, pixels):
        memberships = self.model.predict_proba(self.features(pixels))[0]
        return int(np.argmax(memberships)), memberships.tolist()


def load_gmm(directory):
    import joblib
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from sklearn.utils.validation import check_is_fitted

    pca = joblib.load(directory / "pca50.joblib")
    model = joblib.load(directory / "model.joblib")
    if not isinstance(pca, PCA) or not isinstance(model, GaussianMixture):
        raise ValueError("Expected fitted PCA and GaussianMixture artifacts.")
    check_is_fitted(pca)
    check_is_fitted(model)
    if pca.components_.shape != (50, 784) or model.means_.shape != (10, 50) or model.n_components != 10:
        raise ValueError("Expected a 784-to-50 PCA projection and ten Gaussian components.")

    counts, fit_subset, held_out = load_clustering_evaluation(directory)
    return GaussianMixtureClusterer(model, counts, fit_subset, held_out, pca)


def load_clustering_evaluation(directory):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    info = json.loads((directory / "model_info.json").read_text(encoding="utf-8"))
    metric_keys = ("ARI", "NMI", "purity", "silhouette", "davies_bouldin", "calinski_harabasz")
    fit_subset = {key: float(info[key]) for key in metric_keys}
    if "noise_fraction" in info:
        fit_subset["noise_fraction"] = float(info["noise_fraction"])
    with np.load(directory / "heldout_evaluation.npz", allow_pickle=False) as evaluation:
        ids, counts = evaluation["cluster_ids"], evaluation["digit_counts"]
        labels, assignments = evaluation["true_digits"], evaluation["cluster_predictions"]
    if (
        not np.array_equal(ids, np.arange(10)) or counts.shape != (10, 10)
        or not all(np.issubdtype(values.dtype, np.integer) for values in (counts, labels, assignments))
        or labels.ndim != 1 or not labels.size or assignments.shape != labels.shape
        or np.any((labels < 0) | (labels > 9)) or np.any((assignments < 0) | (assignments > 9))
    ):
        raise ValueError("Invalid held-out clustering evaluation data.")
    observed = np.zeros_like(counts)
    np.add.at(observed, (assignments, labels), 1)
    if not np.array_equal(observed, counts):
        raise ValueError("Held-out counts disagree with exported assignments and labels.")
    held_out = {
        "sample_count": int(labels.size),
        "n_clusters": int(np.unique(assignments).size),
        "noise_fraction": float(np.mean(assignments == -1)),
        "ARI": float(adjusted_rand_score(labels, assignments)),
        "NMI": float(normalized_mutual_info_score(labels, assignments)),
        "purity": float(counts.max(axis=1).sum() / labels.size),
    }
    return counts.tolist(), fit_subset, held_out


@dataclass
class EvaluatedCentroidClusterer(EvaluatedClusterer):
    cluster_sizes: list

    assignment_field = "distances"
    shows_digit_composition = True

    def metadata(self):
        return {
            "name": self.name,
            "n_clusters": self.model.n_clusters,
            "cluster_sizes": self.cluster_sizes,
            "fit_subset": self.fit_subset,
            "held_out": self.held_out,
        }

    def assign(self, pixels):
        features = self.features(pixels)
        distances = self.model.transform(features)[0]
        return int(self.model.predict(features)[0]), distances.tolist()


@dataclass
class MiniBatchKMeansClusterer(EvaluatedCentroidClusterer):
    pca: object

    name = "Mini-Batch k-Means"

    def features(self, pixels):
        return self.pca.transform(np.asarray(pixels, dtype=np.float32).reshape(1, 784))


@dataclass
class AutoencoderKMeansClusterer(EvaluatedCentroidClusterer):
    layers: tuple

    name = "k-Means (Autoencoder AE-32)"

    def features(self, pixels):
        features = np.asarray(pixels, dtype=np.float32).reshape(-1, 784)
        for weights, bias in self.layers[:-1]:
            features = np.maximum(features @ weights.T + bias, 0)
        weights, bias = self.layers[-1]
        return features @ weights.T + bias


def load_autoencoder_kmeans(directory):
    import joblib
    from sklearn.cluster import KMeans as SklearnKMeans
    from sklearn.utils.validation import check_is_fitted

    layers = []
    with np.load(directory / "autoencoder_weights.npz", allow_pickle=False) as bundle:
        for index, inputs, outputs in ((0, 784, 256), (2, 256, 64), (4, 64, 32)):
            weights = bundle[f"encoder.{index}.weight"]
            bias = bundle[f"encoder.{index}.bias"]
            if (
                weights.shape != (outputs, inputs) or bias.shape != (outputs,)
                or weights.dtype != np.float32 or bias.dtype != np.float32
                or not np.isfinite(weights).all() or not np.isfinite(bias).all()
            ):
                raise ValueError(f"Invalid exported encoder layer {index}.")
            layers.append((weights, bias))
    model = joblib.load(directory / "model.joblib")
    if not isinstance(model, SklearnKMeans):
        raise ValueError("Expected a fitted AE-32 KMeans estimator.")
    check_is_fitted(model)
    if model.n_clusters != 10 or model.cluster_centers_.shape != (10, 32):
        raise ValueError("Expected ten 32-feature centroids.")
    counts, fit_subset, held_out = load_clustering_evaluation(directory)
    return AutoencoderKMeansClusterer(
        model, counts, fit_subset, held_out, load_fit_cluster_sizes(directory), tuple(layers),
    )


def load_minibatch_kmeans(directory):
    import joblib
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.utils.validation import check_is_fitted

    pca = joblib.load(directory / "pca95.joblib")
    model = joblib.load(directory / "model.joblib")
    if not isinstance(pca, PCA) or not isinstance(model, MiniBatchKMeans):
        raise ValueError("Expected fitted PCA and MiniBatchKMeans artifacts.")
    check_is_fitted(pca)
    check_is_fitted(model)
    if (
        pca.n_components != 0.95 or pca.whiten or pca.components_.shape != (154, 784)
        or model.n_clusters != 10 or model.cluster_centers_.shape != (10, 154)
    ):
        raise ValueError("Expected unwhitened PCA retaining 95% variance and ten 154-feature centroids.")
    counts, fit_subset, held_out = load_clustering_evaluation(directory)
    return MiniBatchKMeansClusterer(model, counts, fit_subset, held_out, load_fit_cluster_sizes(directory), pca)


def load_fit_cluster_sizes(directory):
    with np.load(directory / "cluster_data.npz", allow_pickle=False) as fit:
        ids, fit_counts, assignments = fit["cluster_ids"], fit["digit_counts"], fit["labels"]
    if (
        not np.array_equal(ids, np.arange(10)) or fit_counts.shape != (10, 10)
        or not np.issubdtype(fit_counts.dtype, np.integer) or np.any(fit_counts < 0)
        or assignments.ndim != 1 or not np.issubdtype(assignments.dtype, np.integer)
        or np.any((assignments < 0) | (assignments > 9))
    ):
        raise ValueError("Invalid fit-subset cluster data.")
    sizes = fit_counts.sum(axis=1)
    if not np.array_equal(sizes, np.bincount(assignments, minlength=10)):
        raise ValueError("Fit-subset sizes disagree with exported assignments.")
    return sizes.tolist()

@dataclass
class WardClusterer:
    pca: object
    images: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    counts: np.ndarray
    metrics: dict

    name = "Agglomerative Clustering (Ward)"
    assignment_field = "nearest_reference"

    def metadata(self):
        return {"name": self.name, "n_clusters": len(self.counts),
                "native_prediction": False, "association": "nearest_fit_sample",
                "cluster_sizes": self.counts.sum(axis=1).tolist(), "fit_subset": self.metrics}

    def project(self, pixels):
        return self.pca.transform(np.asarray(pixels, dtype=np.float32).reshape(1, 784))

    def assign(self, pixels):
        from .preprocessing import preview_url

        query = self.project(pixels)
        distances = np.linalg.norm(self.features - query, axis=1)
        index = int(distances.argmin())
        return int(self.labels[index]), {
            "fit_index": index, "euclidean_distance": float(distances[index]),
            "image": preview_url(self.images[index].reshape(28, 28)),
        }


def load_ward(directory):
    import joblib
    from sklearn.cluster import AgglomerativeClustering

    model = joblib.load(directory / "model.joblib")
    pca = joblib.load(directory / "pca50.joblib")
    info = json.loads((directory / "model_info.json").read_text(encoding="utf-8"))
    with np.load(directory / "fit_dataset.npz") as fit, np.load(directory / "cluster_data.npz") as data:
        images, digits = fit["images"], fit["true_digits"]
        features, labels, counts = data["features"], data["labels"], data["digit_counts"]
        if (not isinstance(model, AgglomerativeClustering) or model.linkage != "ward"
                or model.metric != "euclidean" or model.n_clusters_ != 10
                or not np.array_equal(model.labels_, labels)
                or not np.array_equal(data["cluster_ids"], np.arange(10))
                or images.shape != (10000, 784) or features.shape != (10000, 50)
                or not np.allclose(pca.transform(images), features, atol=1e-5, rtol=1e-5)):
            raise ValueError("Ward fit samples, PCA features or assignments do not match.")
    actual = np.zeros((10, 10), dtype=int)
    np.add.at(actual, (labels, digits), 1)
    if not np.array_equal(actual, counts):
        raise ValueError("Invalid Ward fit-subset digit composition.")
    keys = ("ARI", "NMI", "purity", "silhouette", "davies_bouldin", "calinski_harabasz", "noise_fraction")
    return WardClusterer(pca, images, features, labels, counts, {key: info[key] for key in keys})


@dataclass
class DBSCANClusterer:
    model: object
    pca: object
    images: np.ndarray
    counts: dict
    metrics: dict

    name = "DBSCAN"
    assignment_field = "nearest_core"

    def metadata(self):
        return {
            "name": self.name, "native_prediction": False, "association": "nearest_core_within_eps",
            "epsilon": self.model.eps, "min_samples": self.model.min_samples,
            "core_count": len(self.model.core_sample_indices_),
            "n_clusters": len(self.counts) - 1,
            "cluster_sizes": [sum(row) for label, row in self.counts.items() if label >= 0],
            "noise_count": sum(self.counts[-1]), "digit_counts": self.counts,
            "fit_subset": self.metrics,
        }

    def project(self, pixels):
        return self.pca.transform(np.asarray(pixels, dtype=np.float32).reshape(1, 784))

    def assign(self, pixels):
        from .preprocessing import preview_url

        query = self.project(pixels)
        distances = np.linalg.norm(self.model.components_ - query.astype(float), axis=1)
        nearest = int(distances.argmin())
        index = int(self.model.core_sample_indices_[nearest])
        distance = float(distances[nearest])
        label = int(self.model.labels_[index])
        return (label if distance <= self.model.eps else None), {
            "fit_index": index, "cluster": label, "euclidean_distance": distance,
            "image": preview_url(self.images[index].reshape(28, 28)),
        }


def load_dbscan(directory):
    import joblib
    from sklearn.cluster import DBSCAN

    model = joblib.load(directory / "model.joblib")
    pca = joblib.load(directory / "pca50.joblib")
    info = json.loads((directory / "model_info.json").read_text(encoding="utf-8"))
    with np.load(directory / "fit_dataset.npz") as fit, np.load(directory / "cluster_data.npz") as data:
        images, digits = fit["images"], fit["true_digits"]
        features, labels = data["features"], data["labels"]
        ids, counts = data["cluster_ids"], data["digit_counts"]
    if (not isinstance(model, DBSCAN) or model.metric != "euclidean"
            or images.shape != (10000, 784) or features.shape != (10000, 50)
            or not np.array_equal(labels, model.labels_)
            or not np.array_equal(ids, np.unique(labels)) or -1 not in ids
            or not len(model.core_sample_indices_) or np.any(labels[model.core_sample_indices_] < 0)
            or not np.array_equal(model.components_, features[model.core_sample_indices_])
            or not np.allclose(pca.transform(images), features, atol=1e-5, rtol=1e-5)):
        raise ValueError("DBSCAN fit samples, cores or assignments do not match.")
    actual = [np.bincount(digits[labels == label], minlength=10) for label in ids]
    if not np.array_equal(actual, counts) or np.mean(labels == -1) != info["noise_fraction"]:
        raise ValueError("Invalid DBSCAN fit composition or noise fraction.")
    metrics = {key: info[key] for key in ("ARI", "NMI", "purity", "noise_fraction")}
    for key in ("silhouette", "davies_bouldin", "calinski_harabasz"):
        metrics[key] = info.get(key)
    return DBSCANClusterer(model, pca, images, dict(zip(ids.tolist(), counts.tolist())), metrics)

