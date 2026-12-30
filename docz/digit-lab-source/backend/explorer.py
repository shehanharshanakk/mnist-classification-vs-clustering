"""Read-only traces from the same adapter paths used during inference."""
import json
from functools import lru_cache
from zipfile import ZipFile

from .clustering import (
    KMeans, WardClusterer, DBSCANClusterer, GaussianMixtureClusterer,
    MiniBatchKMeansClusterer, AutoencoderKMeansClusterer,
)
from .models import HogPcaAdapter, NearestCentroidAdapter, SklearnAdapter
from .cnn_ensemble import CnnEnsembleAdapter
from .preprocessing import preprocess, preview_url


@lru_cache(maxsize=3)
def cnn_layers(path):
    # Read architecture metadata without initializing TensorFlow or loading weights.
    with ZipFile(path) as archive:
        layers = json.loads(archive.read("config.json"))["config"]["layers"]
    return [{"type": layer["class_name"], **{
        key: layer["config"][key] for key in
        ("filters", "kernel_size", "pool_size", "activation", "units")
        if key in layer["config"]
    }} for layer in layers]


def explore(model, image):
    stages = {}
    pixels = preprocess(image, trace=stages)
    stages["normalized"] = preview_url(pixels)
    result = {"model": model.name, "stages": stages, "pixels": pixels.ravel().tolist()}
    if isinstance(model, (HogPcaAdapter, NearestCentroidAdapter, KMeans)):
        trace = {}
        batch = model.features(pixels, trace=trace)
        result.update(deskewed=preview_url(trace["deskewed"]),
                      histograms=trace["histograms"].tolist(),
                      settings={key: int(trace[key]) for key in ("cell", "bins", "block")},
                      hog=trace["hog"].tolist())
        if "pca" in trace:
            result["pca"] = trace["pca"].ravel().tolist()
        if getattr(model, "scale", None) is not None:
            result["scale"] = float(model.scale)
    elif isinstance(model, (GaussianMixtureClusterer, MiniBatchKMeansClusterer,
                            WardClusterer, DBSCANClusterer)):
        batch = model.project(pixels) if isinstance(model, (WardClusterer, DBSCANClusterer)) else model.features(pixels)
        result["pca"] = batch.ravel().tolist()
    elif isinstance(model, AutoencoderKMeansClusterer):
        batch = model.features(pixels)
        result["encoder"] = [len(bias) for _, bias in model.layers]
    elif isinstance(model, CnnEnsembleAdapter):
        batch = model.features(pixels)
        result["members"] = [{"name": path.stem, "layers": cnn_layers(path)} for path in model.paths]
    elif isinstance(model, SklearnAdapter):
        batch = model.features(pixels)
    else:
        raise NotImplementedError("This model does not expose its feature pipeline.")
    result.update(shape=list(batch.shape), dtype=str(batch.dtype), features=batch.ravel().tolist())
    return result
