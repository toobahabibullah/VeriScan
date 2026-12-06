from pathlib import Path

import pytest

from ml.config import ConfigError, load_config


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


BASE = """
seed: 7
data:
  image_size: 96
  class_names: [a, b, c]
train:
  epochs: 4
  lr: 0.001
paths:
  data_root: datasets
"""


def test_extends_overrides_and_types(tmp_path: Path) -> None:
    _write(tmp_path / "base.yaml", BASE)
    child = _write(
        tmp_path / "child.yaml",
        "extends: base.yaml\nmodel:\n  name: efficientnet_b0\ntrain:\n  epochs: 6\n",
    )

    cfg = load_config(
        child,
        overrides=[
            "train.epochs=2",
            "model.pretrained=false",
            "data.class_names=[x, y, z]",
        ],
        root=tmp_path,
    )

    assert cfg.train.epochs == 2
    assert cfg.model.pretrained is False
    assert cfg.data.class_names == ("x", "y", "z")
    assert cfg.seed == 7
    assert cfg.resolve_paths(tmp_path).data_root == tmp_path / "datasets"


def test_unknown_key_fails_fast(tmp_path: Path) -> None:
    config = _write(tmp_path / "bad.yaml", "train:\n  epochz: 10\n")
    with pytest.raises(ConfigError, match="Unknown key"):
        load_config(config)


def test_wrong_type_fails_fast(tmp_path: Path) -> None:
    config = _write(tmp_path / "typed.yaml", BASE)
    with pytest.raises(ConfigError, match="integer"):
        load_config(config, overrides=["train.epochs=two"])


def test_invalid_monitor_rejected(tmp_path: Path) -> None:
    config = _write(tmp_path / "monitor.yaml", BASE)
    with pytest.raises(ConfigError, match="monitor"):
        load_config(config, overrides=["train.monitor=auc"])


def test_default_checkpoint_follows_run_name(tmp_path: Path) -> None:
    config = _write(tmp_path / "base.yaml", BASE + "\ninference:\n  checkpoint: null\n")
    cfg = load_config(config, root=tmp_path)
    expected = tmp_path / "ml/models/checkpoints/efficientnet_b0/best.pt"
    assert cfg.default_checkpoint(tmp_path) == expected


def test_casia_jpeg_recompression_can_be_disabled() -> None:
    config = Path(__file__).parents[1] / "ml/configs/experiments/casia2_cnn.yaml"

    assert load_config(config).data.jpeg_recompression is True
    assert (
        load_config(config, overrides=["data.jpeg_recompression=false"])
        .data.jpeg_recompression
        is False
    )
