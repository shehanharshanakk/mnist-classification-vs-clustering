import numpy as np
import pytest

from backend.cnn_ensemble import CnnEnsembleAdapter


def test_cnn_ensemble_lazily_loads_once_and_averages_all_members(monkeypatch):
    calls = []
    loads = []
    pixels = np.linspace(0, 1, 784, dtype=np.float32).reshape(28, 28)

    def member(weights):
        def predict(batch, *, training):
            assert training is False
            assert batch.shape == (1, 28, 28, 1) and batch.dtype == np.float32
            np.testing.assert_array_equal(batch[0, :, :, 0], pixels)
            calls.append(weights)
            return np.asarray([weights + [0] * 8], dtype=np.float32)
        return predict

    def load(paths):
        loads.append(paths)
        return tuple(member(weights) for weights in ([1, 0], [0, 1], [0, 1]))

    monkeypatch.setattr("backend.cnn_ensemble.load_members", load)
    adapter = CnnEnsembleAdapter("CNN Ensemble", (), tuple(range(10)))
    assert loads == []
    for _ in range(2):
        result = adapter.predict(pixels)
        assert result["digit"] == 1
        assert result["score"]["value"] == pytest.approx(2 / 3)
        assert len(result["distribution"]) == 10
    assert loads == [()]
    assert calls == [[1, 0], [0, 1], [0, 1]] * 2
