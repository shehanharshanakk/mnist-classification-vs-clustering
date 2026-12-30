"""Verified training-set members. Held-out evaluation labels never enter this index."""
from dataclasses import dataclass

import numpy as np

from .clustering import AutoencoderKMeansClusterer, WardClusterer, DBSCANClusterer
from .preprocessing import preview_url


@dataclass
class Gallery:
    images: np.ndarray
    digits: np.ndarray
    features: np.ndarray
    labels: np.ndarray

    def examples(self, model, cluster, pixels, limit):
        indices = np.flatnonzero(self.labels == cluster)
        distances = None
        if pixels is not None:
            query = (model.project(pixels) if isinstance(model, (WardClusterer, DBSCANClusterer))
                     else model.features(pixels))
            distances = np.linalg.norm(self.features - query.astype(float), axis=1)
            indices = indices[np.argsort(distances[indices], kind="stable")]
        return [{"fit_index": int(i), "digit": int(self.digits[i]),
                 "image": preview_url(self.images[i].reshape(28, 28)),
                 "distance": None if distances is None else float(distances[i])}
                for i in indices[:limit]]


def load_gallery(model, directory, fit):
    images, digits = fit
    with np.load(directory / "cluster_data.npz") as data:
        features, labels = data["features"], data["labels"]
        ids, counts = data["cluster_ids"], data["digit_counts"]
    transformed = (model.features(images) if isinstance(model, AutoencoderKMeansClusterer)
                   else model.pca.transform(images))
    if isinstance(model, WardClusterer):
        expected = model.labels
    elif isinstance(model, DBSCANClusterer):
        expected = model.model.labels_
    else:
        expected = model.model.predict(features)
    if (images.shape != (10000, 784) or digits.shape != (len(images),)
            or features.shape != transformed.shape
            or not np.allclose(features, transformed, atol=2e-5, rtol=1e-5)
            or not np.array_equal(labels, expected) or not np.array_equal(ids, np.unique(labels))
            or not np.array_equal(counts, [np.bincount(digits[labels == i], minlength=10) for i in ids])):
        raise ValueError("Image order, fitted labels or digit counts disagree with the export.")
    return Gallery(images, digits, features, labels)

