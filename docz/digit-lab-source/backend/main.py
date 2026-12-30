import numpy as np
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .clustering import (
    DBSCANClusterer, load_dbscan, EvaluatedClusterer,
    load_autoencoder_kmeans, load_gmm, load_kmeans, load_labeled_counts,
    load_minibatch_kmeans, load_ward, WardClusterer, summarize_labeled_cluster,
)
from .models import load_registry
from .explorer import explore
from .gallery import load_gallery
from .preprocessing import MAX_DATA_URL, InvalidDrawing, preprocess, preview_url

ROOT = Path(__file__).resolve().parents[1]
MAX_BODY = MAX_DATA_URL + 1024
logger = logging.getLogger(__name__)


class ImageRequest(BaseModel):
    image: str = Field(max_length=MAX_DATA_URL)


class PredictionRequest(ImageRequest):
    model: str | None = None


class GalleryRequest(PredictionRequest):
    model: str
    cluster: int = Field(ge=0)
    nearest: bool = False
    limit: int = Field(default=6, ge=1, le=36)


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in {"/predict", "/preprocess", "/cluster", "/cluster/compare", "/features", "/cluster/samples"}:
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(chunk) + len(body) > MAX_BODY:
                await JSONResponse({"detail": "Request exceeds the PNG upload limit."}, status_code=413)(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body"):
                break

        async def replay():
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def create_app(model_dir=None, mock=None, serve_frontend=True):
    @asynccontextmanager
    async def lifespan(app):
        app.state.mock = os.getenv("DIGIT_MOCK_MODE") == "1" if mock is None else mock
        directory = Path(model_dir or ROOT / "models")
        app.state.adapters = [] if app.state.mock else load_registry(directory)
        app.state.clusterers = {}
        app.state.galleries = {}
        fit = None
        app.state.labeled_cluster_counts = {}
        artifact = directory / "kmeans_model.npz"
        if artifact.is_file() and not app.state.mock:
            try:
                clusterer = load_kmeans(artifact)
                app.state.clusterers[clusterer.name] = clusterer
            except (KeyError, OSError, ValueError):
                logger.exception("Could not load k-Means from %s", artifact)
        evaluation = directory / "kmeans_labeled_evaluation.npz"
        clusterer = app.state.clusterers.get("k-Means")
        if clusterer is not None and evaluation.is_file():
            try:
                app.state.labeled_cluster_counts[clusterer.name] = load_labeled_counts(
                    evaluation, len(clusterer.centroids),
                )
            except (KeyError, OSError, ValueError):
                logger.exception("Could not read labeled cluster counts from %s", evaluation)
        if not app.state.mock:
            for folder, load in (
                ("gmm_pca50", load_gmm),
                ("minibatch_kmeans_pca95", load_minibatch_kmeans),
                ("kmeans_ae32", load_autoencoder_kmeans),
                ("agglomerative_ward_pca50", load_ward),
                ("dbscan_pca50", load_dbscan),
            ):
                artifact_dir = directory / folder
                if artifact_dir.is_dir():
                    try:
                        fitted = load(artifact_dir)
                        app.state.clusterers[fitted.name] = fitted
                        if isinstance(fitted, EvaluatedClusterer):
                            app.state.labeled_cluster_counts[fitted.name] = fitted.heldout_counts
                    except Exception:
                        logger.exception("Could not load clustering model from %s", artifact_dir)
                        continue
                    try:
                        if fit is None:
                            with np.load(directory / "agglomerative_ward_pca50" / "fit_dataset.npz") as dataset:
                                fit = dataset["images"], dataset["true_digits"]
                        app.state.galleries[fitted.name] = load_gallery(fitted, artifact_dir, fit)
                    except Exception:
                        logger.exception("Gallery unavailable for %s", fitted.name)
        logging.getLogger("uvicorn.error").info(
            "Loaded %d classifier(s): %s",
            len(app.state.adapters),
            ", ".join(adapter.name for adapter in app.state.adapters) or "none",
        )
        yield

    app = FastAPI(title="Handwritten Digit Lab", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(BodyLimit)

    def mode(request):
        state = request.app.state
        return "mock" if state.mock else "real" if state.adapters else "preprocess_only"

    def process(payload):
        try:
            return preprocess(payload.image)
        except InvalidDrawing as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "mode": mode(request), "models": [model.name for model in request.app.state.adapters]}

    @app.post("/preprocess")
    def prepare(payload: ImageRequest):
        return {"preview": preview_url(process(payload)), "width": 28, "height": 28}

    @app.post("/features")
    def features(payload: PredictionRequest, request: Request):
        state = request.app.state
        model = state.clusterers.get(payload.model)
        if model is None:
            model = next((item for item in state.adapters if item.name == payload.model), None)
        if model is None:
            raise HTTPException(status_code=404, detail="Choose a loaded model to explore.")
        try:
            return explore(model, payload.image)
        except InvalidDrawing as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/clustering/models")
    def clustering_models(request: Request):
        return {"models": [model.metadata() for model in request.app.state.clusterers.values()]}

    @app.post("/cluster/samples")
    def samples(payload: GalleryRequest, request: Request):
        gallery = request.app.state.galleries.get(payload.model)
        if gallery is None:
            raise HTTPException(status_code=404, detail="No verified fitted gallery for this model.")
        model = request.app.state.clusterers[payload.model]
        pixels = process(payload) if payload.nearest else None
        return {"samples": gallery.examples(model, payload.cluster, pixels, payload.limit)}

    @app.post("/cluster")
    def cluster(payload: PredictionRequest, request: Request):
        models = request.app.state.clusterers
        model = models.get(payload.model) if payload.model is not None else next(iter(models.values()), None)
        if model is None:
            raise HTTPException(status_code=404, detail="The clustering model is not loaded.")
        return assign_cluster(model, process(payload), request)

    @app.post("/cluster/compare")
    def compare_clusters(payload: ImageRequest, request: Request):
        pixels = process(payload)
        results, errors = [], []
        for model in request.app.state.clusterers.values():
            try:
                result = assign_cluster(model, pixels, request)
                result.setdefault("native_prediction", True)
                results.append(result)
            except Exception:
                logger.exception("Cluster assignment failed for %s", model.name)
                errors.append({"model": model.name, "message": "Assignment failed. Check the backend log."})
        return {"results": results, "errors": errors}

    def assign_cluster(model, pixels, request):
        cluster_id, values = model.assign(pixels)
        assignment_field = getattr(model, "assignment_field", "distances")
        result = {"model": model.name, "cluster": cluster_id, assignment_field: values, "preview": preview_url(pixels)}
        if isinstance(model, DBSCANClusterer):
            result.update(native_prediction=False, association="approximate_nearest_core_within_eps",
                          epsilon=model.model.eps, noise_like=cluster_id is None)
            return result
        if isinstance(model, WardClusterer):
            row = model.counts[cluster_id].tolist()
            summary = summarize_labeled_cluster(row)
            summary["fit_total"] = summary.pop("validation_total")
            result.update(native_prediction=False, association="approximate_nearest_fit_sample",
                          fit_composition={**summary, "digit_counts": row})
        counts = request.app.state.labeled_cluster_counts.get(model.name)
        if counts is not None:
            result["labeled_evaluation"] = summarize_labeled_cluster(counts[cluster_id])
            if getattr(model, "shows_digit_composition", False):
                result["labeled_evaluation"]["digit_counts"] = counts[cluster_id]
        return result

    @app.post("/predict")
    def predict(payload: PredictionRequest, request: Request):
        adapters = request.app.state.adapters
        if payload.model is not None:
            adapters = [adapter for adapter in adapters if adapter.name == payload.model]
            if not adapters:
                raise HTTPException(status_code=404, detail="The selected model is not loaded.")
        pixels = process(payload)
        current_mode = mode(request)
        predictions, errors = [], []
        if current_mode == "mock":
            predictions.append({"model": "Mock classifier", "digit": 7})
        for adapter in adapters:
            try:
                predictions.append(adapter.predict(pixels))
            except Exception:
                logger.exception("Inference failed for %s", adapter.name)
                errors.append({"model": adapter.name, "message": "Inference failed. Check the backend log."})
        return {"mode": current_mode, "preview": preview_url(pixels), "predictions": predictions, "errors": errors}

    if serve_frontend and (ROOT / "frontend/dist/index.html").is_file():
        app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True), name="frontend")
    return app


app = create_app()
