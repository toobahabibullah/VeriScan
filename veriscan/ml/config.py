"""Typed YAML configuration for VeriScan AI.

Design goals (useful to explain in an interview):

* One source of truth for hyperparameters, shared by training, evaluation,
  the API and the notebooks.
* Fail fast: unknown keys and wrong types raise ``ConfigError`` instead of
  being silently ignored (a typo in ``batch_size`` should not train quietly
  with the default batch size).
* Composable: experiment files use ``extends: ../base.yaml`` and only list
  their differences.
* Portable: all paths are relative to the project root unless absolute, so the
  same file works on a laptop and on Colab with ``--set paths.manifest=...``.

Usage::

    cfg = load_config("ml/configs/experiments/efficientnet_b0.yaml")
    print(cfg.data.image_size, cfg.model.name)
    cfg = load_config(path, overrides=["train.epochs=1", "model.pretrained=false"])
"""

from __future__ import annotations

import copy
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

# ``ml/config.py`` -> parents[0] = ml/, parents[1] = veriscan/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

_TOP_LEVEL_KEYS = {"seed", "paths", "data", "model", "train", "evaluation", "explain", "inference"}


class ConfigError(ValueError):
    """Raised for malformed YAML, unknown keys, or invalid overrides."""


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PathsConfig:
    data_root: str = "ml/datasets"
    manifest: str = "ml/data/manifests/dataset.csv"
    checkpoints: str = "ml/models/checkpoints"
    logs: str = "ml/models/logs"
    reports: str = "reports"


@dataclass(frozen=True)
class ResolvedPaths:
    """Absolute paths derived from :class:`PathsConfig`."""

    data_root: Path
    manifest: Path
    checkpoints: Path
    logs: Path
    reports: Path


@dataclass(frozen=True)
class DataConfig:
    image_size: int = 224
    class_names: tuple[str, ...] = ("real", "ai_generated")
    jpeg_recompression: bool = False
    max_per_class: int = 0
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    num_workers: int = 4
    pin_memory: bool = True
    crop_scale_min: float = 0.85
    hflip_p: float = 0.5
    max_rotation: float = 7.0
    brightness_contrast: float = 0.1

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass(frozen=True)
class ModelConfig:
    name: str = "efficientnet_b0"
    pretrained: bool = True
    drop_rate: float = 0.2
    drop_path_rate: float = 0.1
    freeze_backbone: bool = False
    head_type: str = "linear"
    head_hidden_dim: int = 256


@dataclass(frozen=True)
class TrainConfig:
    run_name: str = "efficientnet_b0"
    epochs: int = 20
    batch_size: int = 32
    optimizer: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    class_weights: str = "balanced"
    amp: bool = True
    grad_clip_norm: float = 1.0
    scheduler: str = "cosine"
    warmup_epochs: int = 1
    early_stopping_patience: int = 5
    monitor: str = "macro_f1"


@dataclass(frozen=True)
class EvalConfig:
    batch_size: int = 64
    save_misclassified: int = 25


@dataclass(frozen=True)
class ExplainConfig:
    method: str = "gradcam"
    target_layer: str | None = None
    alpha: float = 0.45


@dataclass(frozen=True)
class InferenceConfig:
    checkpoint: str | None = None
    device: str = "auto"
    max_upload_mb: int = 10


@dataclass(frozen=True)
class Config:
    seed: int
    paths: PathsConfig
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    evaluation: EvalConfig
    explain: ExplainConfig
    inference: InferenceConfig

    def resolve_paths(self, root: Path = PROJECT_ROOT) -> ResolvedPaths:
        return ResolvedPaths(
            data_root=_resolve_path(self.paths.data_root, root),
            manifest=_resolve_path(self.paths.manifest, root),
            checkpoints=_resolve_path(self.paths.checkpoints, root),
            logs=_resolve_path(self.paths.logs, root),
            reports=_resolve_path(self.paths.reports, root),
        )

    def default_checkpoint(self, root: Path = PROJECT_ROOT) -> Path:
        """Checkpoint used for inference when none is configured explicitly."""
        if self.inference.checkpoint:
            return _resolve_path(self.inference.checkpoint, root)
        return self.resolve_paths(root).checkpoints / self.train.run_name / "best.pt"


# --------------------------------------------------------------------------- #
# YAML loading (with ``extends`` inheritance)
# --------------------------------------------------------------------------- #
def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_raw(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    seen = set() if seen is None else seen
    if path in seen:
        chain = " -> ".join(str(p) for p in (*seen, path))
        raise ConfigError(f"Circular 'extends' chain: {chain}")
    seen.add(path)

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config root must be a mapping, got {type(raw).__name__}: {path}")

    parent = raw.pop("extends", None)
    if parent:
        parent_path = Path(str(parent))
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        raw = _deep_merge(_load_raw(parent_path, seen), raw)

    seen.discard(path)
    return raw


def _parse_override(raw: str) -> tuple[str, Any]:
    key, sep, value = raw.partition("=")
    key = key.strip()
    if not sep or not key:
        raise ConfigError(f"Override must look like 'section.key=value', got: {raw!r}")
    try:
        parsed = yaml.safe_load(value)
    except yaml.YAMLError:
        parsed = value
    return key, parsed


def _set_nested(data: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    if any(not part for part in parts):
        raise ConfigError(f"Invalid override key: {dotted_key!r}")
    node = data
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot override through non-mapping key: {dotted_key!r}")
        node = child
    node[parts[-1]] = value


# --------------------------------------------------------------------------- #
# Typed construction
# --------------------------------------------------------------------------- #
def _coerce_scalar(value: Any, default: Any, dotted: str) -> Any:
    """Validate ``value`` against the type of the dataclass default."""
    if default is None:
        if value is None or isinstance(value, str):
            return value
        raise ConfigError(f"'{dotted}' must be a string or null, got {type(value).__name__}")

    # bool must be checked before int: bool is a subclass of int in Python.
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"'{dotted}' must be true/false, got {value!r}")
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"'{dotted}' must be an integer, got {value!r}")
        return value
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"'{dotted}' must be a number, got {value!r}")
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"'{dotted}' must be a string, got {value!r}")
        return value
    if isinstance(default, tuple):
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ConfigError(f"'{dotted}' must be a list of strings, got {value!r}")
        if not value or not all(isinstance(item, str) for item in value):
            raise ConfigError(f"'{dotted}' must be a non-empty list of strings, got {value!r}")
        return tuple(value)

    raise ConfigError(f"Unsupported default type for '{dotted}': {type(default).__name__}")


def _build_section(cls: type, data: Any, prefix: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"'{prefix}' must be a mapping, got {type(data).__name__}")

    known = {field.name: field for field in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"Unknown key(s) under '{prefix}': {', '.join(unknown)}")

    kwargs: dict[str, Any] = {}
    for name, field in known.items():
        if name not in data:
            continue
        default = field.default if field.default is not MISSING else field.default_factory()  # type: ignore[misc]
        dotted = f"{prefix}.{name}" if prefix else name
        kwargs[name] = _coerce_scalar(data[name], default, dotted)
    return cls(**kwargs)


def _build_config(raw: Mapping[str, Any]) -> Config:
    unknown = sorted(set(raw) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(f"Unknown top-level config key(s): {', '.join(unknown)}")

    try:
        cfg = Config(
            seed=_coerce_scalar(raw.get("seed", 1337), 1337, "seed"),
            paths=_build_section(PathsConfig, raw.get("paths", {}), "paths"),
            data=_build_section(DataConfig, raw.get("data", {}), "data"),
            model=_build_section(ModelConfig, raw.get("model", {}), "model"),
            train=_build_section(TrainConfig, raw.get("train", {}), "train"),
            evaluation=_build_section(EvalConfig, raw.get("evaluation", {}), "evaluation"),
            explain=_build_section(ExplainConfig, raw.get("explain", {}), "explain"),
            inference=_build_section(InferenceConfig, raw.get("inference", {}), "inference"),
        )
    except TypeError as exc:  # defensive: required dataclass field missing
        raise ConfigError(f"Could not build config: {exc}") from exc

    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    data, train = cfg.data, cfg.train

    if cfg.seed < 0:
        raise ConfigError("seed must be >= 0")
    if len(set(data.class_names)) != len(data.class_names):
        raise ConfigError(f"class_names must be unique: {data.class_names}")
    if data.image_size < 32:
        raise ConfigError("data.image_size must be >= 32")
    if data.max_per_class < 0:
        raise ConfigError("data.max_per_class must be >= 0 (0 means no limit)")
    if data.num_workers < 0:
        raise ConfigError("data.num_workers must be >= 0")
    for name in ("val_fraction", "test_fraction"):
        value = getattr(data, name)
        if not 0.0 <= value < 1.0:
            raise ConfigError(f"data.{name} must be in [0, 1)")
    if data.val_fraction + data.test_fraction >= 1.0:
        raise ConfigError("data.val_fraction + data.test_fraction must be < 1.0")

    if train.epochs < 1 or train.batch_size < 1:
        raise ConfigError("train.epochs and train.batch_size must be >= 1")
    if train.lr <= 0 or train.weight_decay < 0:
        raise ConfigError("train.lr must be > 0 and train.weight_decay >= 0")
    if train.optimizer not in {"adamw", "sgd"}:
        raise ConfigError("train.optimizer must be one of: adamw, sgd")
    if train.scheduler not in {"cosine", "none"}:
        raise ConfigError("train.scheduler must be one of: cosine, none")
    if train.monitor not in {"macro_f1", "val_loss"}:
        raise ConfigError("train.monitor must be one of: macro_f1, val_loss")
    if train.class_weights not in {"balanced", "none"}:
        raise ConfigError("train.class_weights must be one of: balanced, none")
    if train.warmup_epochs < 0 or train.early_stopping_patience < 0:
        raise ConfigError("warmup_epochs and early_stopping_patience must be >= 0")
    if cfg.model.head_type not in {"linear", "mlp"}:
        raise ConfigError("model.head_type must be one of: linear, mlp")
    if cfg.model.head_hidden_dim < 1:
        raise ConfigError("model.head_hidden_dim must be >= 1")

    if cfg.explain.method != "gradcam":
        raise ConfigError("explain.method must be 'gradcam' (only implemented method)")
    if not 0.0 <= cfg.explain.alpha <= 1.0:
        raise ConfigError("explain.alpha must be in [0, 1]")

    if cfg.inference.device not in {"auto", "cpu", "cuda", "mps"}:
        raise ConfigError("inference.device must be one of: auto, cpu, cuda, mps")
    if cfg.inference.max_upload_mb <= 0:
        raise ConfigError("inference.max_upload_mb must be > 0")


# --------------------------------------------------------------------------- #
# Public helpers
# --------------------------------------------------------------------------- #
def load_config(
    path: str | Path,
    overrides: Iterable[str] | None = None,
    root: Path = PROJECT_ROOT,
) -> Config:
    """Load, merge, override and validate a YAML config.

    Args:
        path: Config file, usually an experiment file under ``ml/configs/``.
        overrides: Strings like ``"train.epochs=3"``. Values are parsed as
            YAML, so ``false``, ``0.1`` and ``null`` keep their types.
        root: Base directory for relative paths inside the config.
    """
    raw = _load_raw(Path(path))
    for override in overrides or ():
        key, value = _parse_override(override)
        _set_nested(raw, key, value)

    cfg = _build_config(raw)

    # Normalise relative paths once here; downstream code always gets Paths.
    cfg.resolve_paths(root)
    return cfg


def _resolve_path(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path)


def to_dict(cfg: Config) -> dict[str, Any]:
    """JSON/YAML-safe snapshot (tuples become lists) for logging/checkpoints."""
    return _plain(asdict(cfg))


def save_config(cfg: Config, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(to_dict(cfg), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return destination


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


__all__ = [
    "PROJECT_ROOT",
    "Config",
    "ConfigError",
    "DataConfig",
    "EvalConfig",
    "ExplainConfig",
    "InferenceConfig",
    "ModelConfig",
    "PathsConfig",
    "ResolvedPaths",
    "TrainConfig",
    "load_config",
    "save_config",
    "to_dict",
]
