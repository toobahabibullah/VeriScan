from types import SimpleNamespace

import numpy as np

from ml.eval.evaluate import _metrics_by_format


def test_format_metrics_use_each_manifest_path_format() -> None:
    output = SimpleNamespace(
        paths=[
            "Au/a.jpg",
            "Tp/a.tif",
            "Au/b.bmp",
            "Tp/b.jpg",
            "Au/c.jpg",
            "Tp/c.jpg",
            "Au/d.tif",
            "Tp/d.bmp",
            "Au/c.webp",
        ],
        y_true=[0, 1, 0, 1, 0, 1, 0, 1, 0],
        y_pred=[0, 0, 1, 1, 1, 0, 0, 1, 1],
        y_prob=np.asarray(
            [
                [0.9, 0.1],
                [0.8, 0.2],
                [0.3, 0.7],
                [0.2, 0.8],
                [0.1, 0.9],
                [0.9, 0.1],
                [0.9, 0.1],
                [0.1, 0.9],
                [0.1, 0.9],
            ]
        ),
    )

    metrics = _metrics_by_format(output, ("authentic", "manipulated"))

    assert set(metrics) == {"bmp", "jpg", "tif"}
    assert metrics["jpg"]["num_samples"] == 4
    assert metrics["jpg"]["accuracy"] == 0.5
    assert metrics["tif"]["num_samples"] == 2
    assert metrics["bmp"]["num_samples"] == 2
    assert metrics["bmp"]["accuracy"] == 0.5


def test_format_metrics_require_prediction_paths() -> None:
    output = SimpleNamespace(
        paths=[],
        y_true=[0],
        y_pred=[0],
        y_prob=np.asarray([[1.0, 0.0]]),
    )

    try:
        _metrics_by_format(output, ("authentic", "manipulated"))
    except ValueError as exc:
        assert "one image path per prediction" in str(exc)
    else:
        raise AssertionError("Expected missing evaluation paths to fail")
