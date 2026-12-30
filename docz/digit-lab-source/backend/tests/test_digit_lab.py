from io import BytesIO
from base64 import b64decode
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import create_app
from backend.preprocessing import InvalidDrawing, preprocess, preview_url


@pytest.mark.parametrize(("row", "expected"), [
    (None, None),
    ([-1] + [0] * 9, None),
    ([0, 2, 0, 7] + [0] * 6, {"validation_total": 9, "count_per_dominant_digit": 7, "dominant_digits": [3]}),
    ([0, 2, 0, 2] + [0] * 6, {"validation_total": 4, "count_per_dominant_digit": 2, "dominant_digits": [1, 3]}),
    ([0] * 10, {"validation_total": 0, "count_per_dominant_digit": 0, "dominant_digits": []}),
])
def test_cluster_labeled_evaluation_is_optional(tmp_path, monkeypatch, row, expected):
    (tmp_path / "kmeans_model.npz").touch()
    monkeypatch.setattr("backend.main.load_kmeans", lambda _: SimpleNamespace(
        name="k-Means", centroids=np.zeros((10, 100)), assign=lambda pixels: (4, [1.0] * 4 + [0.0] + [1.0] * 5),
    ))
    if row is not None:
        counts = np.zeros((10, 10), dtype=int)
        counts[4] = row
        np.savez(tmp_path / "kmeans_labeled_evaluation.npz", counts=counts)
    with TestClient(create_app(model_dir=tmp_path, mock=False, serve_frontend=False)) as client:
        response = client.post("/cluster", json={"image": drawing(), "model": "k-Means"})
    assert response.status_code == 200
    assert response.json()["cluster"] == 4
    assert response.json().get("labeled_evaluation") == expected


def drawing(origin=(10, 20), width=8, reverse=False):
    image = Image.new("L", (120, 120), 255 if reverse else 0)
    x, y = origin
    ImageDraw.Draw(image).line(
        [(x, y + 10), (x + 12, y), (x + 12, y + 55)],
        fill=0 if reverse else 255,
        width=width,
    )
    return preview_url(np.asarray(image) / 255)


@pytest.mark.parametrize("width", [2, 8, 22])
def test_off_center_and_stroke_width(width):
    pixels = preprocess(drawing(width=width))
    assert pixels.shape == (28, 28)
    assert pixels.dtype == np.float32
    assert 0 <= pixels.min() < pixels.max() <= 1
    ys, xs = np.where(pixels > 0)
    assert min(ys.min(), xs.min()) >= 4
    assert max(ys.max(), xs.max()) <= 23
    assert abs((xs.min() + xs.max()) / 2 - 13.5) <= 1.5
    assert np.any((pixels > 0) & (pixels < 1))


def test_translation_and_polarity():
    np.testing.assert_array_equal(preprocess(drawing()), preprocess(drawing((55, 30), reverse=True)))


@pytest.mark.parametrize("value", [0, 1])
def test_blank(value):
    with pytest.raises(InvalidDrawing, match="No handwriting"):
        preprocess(preview_url(np.full((28, 28), value)))


@pytest.mark.parametrize("image", ["broken", "data:image/png;base64,!?!", "data:image/png;base64,AAAA"])
def test_malformed(image):
    with pytest.raises(InvalidDrawing):
        preprocess(image)


def test_routes_without_artifacts(tmp_path):
    with TestClient(create_app(tmp_path, mock=False, serve_frontend=False)) as client:
        assert client.get("/health").json() == {"status": "ok", "mode": "preprocess_only", "models": []}
        payload = {"image": drawing()}
        response = client.post("/preprocess", json=payload)
        assert response.status_code == 200
        prepared = response.json()
        assert prepared["width"] == prepared["height"] == 28
        image = Image.open(BytesIO(b64decode(prepared["preview"].split(",")[1])))
        np.testing.assert_array_equal(np.asarray(image), np.rint(preprocess(payload["image"]) * 255))
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.json() == {"mode": "preprocess_only", "preview": prepared["preview"], "predictions": [], "errors": []}


@pytest.mark.parametrize("route", ["/predict", "/preprocess"])
def test_route_rejections(tmp_path, route):
    with TestClient(create_app(tmp_path, mock=False, serve_frontend=False)) as client:
        assert client.post(route, json={"image": "invalid"}).status_code == 422
        assert client.post(route, json={"image": preview_url(np.zeros((28, 28)))}).status_code == 422
        assert client.post(route, json={"image": preview_url(np.zeros((1, 2049)))}).status_code == 422
        assert client.post(route, json={"image": "x" * 5_600_000}).status_code == 413


def test_mock_still_requires_real_input(tmp_path):
    with TestClient(create_app(tmp_path, mock=True, serve_frontend=False)) as client:
        assert client.get("/health").json()["mode"] == "mock"
        result = client.post("/predict", json={"image": drawing()}).json()
        assert result["mode"] == "mock"
        assert result["predictions"] == [{"model": "Mock classifier", "digit": 7}]
        assert result["preview"] == preview_url(preprocess(drawing()))
        assert client.post("/predict", json={"image": "bad"}).status_code == 422


def test_name_does_not_install_model(tmp_path):
    (tmp_path / "registry.json").write_text(
        '[{"name":"k-NN","artifact":"missing.joblib","kind":"sklearn"}]', encoding="utf-8"
    )
    with TestClient(create_app(tmp_path, mock=False, serve_frontend=False)) as client:
        assert client.get("/health").json()["models"] == []


def test_predict_selects_only_loaded_models(tmp_path, monkeypatch):
    calls = []

    class TestAdapter:
        def __init__(self, name):
            self.name = name

        def predict(self, pixels):
            calls.append(self.name)
            return {"model": self.name, "digit": 1}

    monkeypatch.setattr("backend.main.load_registry", lambda _: [TestAdapter("k-NN"), TestAdapter("QDA")])
    with TestClient(create_app(tmp_path, mock=False, serve_frontend=False)) as client:
        payload = {"image": drawing()}
        response = client.post("/predict", json={**payload, "model": "k-NN"})
        assert response.status_code == 200
        assert response.json()["predictions"] == [{"model": "k-NN", "digit": 1}]
        assert calls == ["k-NN"]
        assert client.post("/predict", json={**payload, "model": "CNN"}).status_code == 404
        assert calls == ["k-NN"]
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert calls == ["k-NN", "k-NN", "QDA"]


def test_cluster_compare_shared_input_and_partial_failure(tmp_path):
    app = create_app(model_dir=tmp_path, mock=False, serve_frontend=False)
    seen = []

    def assign(pixels):
        seen.append(pixels)
        return 0, [0.1]

    def failed(pixels):
        raise ValueError("Unavailable")

    with TestClient(app) as client:
        app.state.clusterers = {name: SimpleNamespace(name=name, assign=fn)
                                for name, fn in [("a", assign), ("b", failed), ("c", assign)]}
        assert client.post("/cluster/compare", json={"image": "invalid"}).status_code == 422
        body = client.post("/cluster/compare", json={"image": drawing()}).json()
    assert seen[0] is seen[1]
    assert [row["model"] for row in body["results"]] == ["a", "c"]
    assert all(row["native_prediction"] for row in body["results"])
    assert body["errors"][0]["model"] == "b"


def test_feature_explorer_traces_actual_input(tmp_path):
    from backend.models import HogPcaAdapter, SklearnAdapter
    from backend.advanced_svm import deskew_centre, hog_features

    app = create_app(model_dir=tmp_path, mock=False, serve_frontend=False)
    settings = dict(cell=4, bins=9, block=2)
    adapter = HogPcaAdapter("scaled", None, np.zeros(1296), np.eye(100, 1296), settings, 0.5)
    image = drawing()
    pixels = preprocess(image)
    with TestClient(app) as client:
        app.state.adapters = [adapter, SklearnAdapter("raw", None)]
        for name in ("raw", "scaled"):
            response = client.post("/features", json={"model": name, "image": image})
            assert response.status_code == 200
            body = response.json()
            assert body["stages"]["normalized"] == preview_url(pixels)
            np.testing.assert_array_equal(body["pixels"], pixels.ravel())
            if name == "raw":
                assert body["features"] == body["pixels"]
                assert "hog" not in body
            else:
                np.testing.assert_array_equal(body["hog"], hog_features(deskew_centre(pixels), **settings))
                np.testing.assert_array_equal(body["pca"], body["hog"][:100])
                np.testing.assert_array_equal(body["features"], adapter.features(pixels).ravel())
                assert np.shape(body["histograms"]) == (7, 7, 9)
        assert client.post("/features", json={"model": "missing", "image": image}).status_code == 404
        blank = preview_url(np.zeros((28, 28)))
        assert client.post("/features", json={"model": "raw", "image": blank}).status_code == 422


def test_gallery_member_order_and_labels(tmp_path):
    from backend.gallery import Gallery
    app = create_app(model_dir=tmp_path, mock=False, serve_frontend=False)
    gallery = Gallery(np.zeros((4, 784)), np.array([9, 4, 8, 1]),
                      np.array([[4], [0], [2], [3]]), np.array([0, 1, 0, 0]))
    with TestClient(app) as client:
        app.state.clusterers["sample"] = SimpleNamespace(features=lambda pixels: np.array([[0]]))
        app.state.galleries["sample"] = gallery
        payload = dict(model="sample", image=drawing(), cluster=0, limit=2)
        def fetch(**options):
            return client.post("/cluster/samples", json={**payload, **options})
        assert [x["digit"] for x in fetch().json()["samples"]] == [9, 8]
        assert [x["fit_index"] for x in fetch(nearest=True).json()["samples"]] == [2, 3]
        assert fetch(cluster=-1).status_code == 422
        assert fetch(limit=10000).status_code == 422
        assert fetch(model="k-Means").status_code == 404
