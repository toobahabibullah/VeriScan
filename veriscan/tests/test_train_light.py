from collections import Counter
from pathlib import Path

import torch

from ml.config import load_config
from ml.data.manifest import ManifestRecord
from ml.explain.gradcam import GradCAM, resolve_target_layer
from ml.models.factory import build_model_from_config, load_checkpoint, save_checkpoint
from ml.train.train_light import limit_records_per_class


ROOT = Path(__file__).parents[1]


def test_light_configs_have_dataset_specific_caps_and_transforms() -> None:
    cifake = load_config(ROOT / "ml/configs/experiments/cifake_light.yaml")
    casia = load_config(ROOT / "ml/configs/experiments/casia2_light.yaml")

    assert cifake.data.max_per_class == 5000
    assert cifake.data.image_size == 224
    assert cifake.data.jpeg_recompression is False
    assert casia.data.max_per_class == 0
    assert casia.data.jpeg_recompression is True
    assert cifake.model.head_type == casia.model.head_type == "mlp"


def test_subset_cap_preserves_splits_and_whole_groups() -> None:
    labels = ("real", "ai_generated")
    records = []
    for split, group_count in (("train", 4), ("val", 2), ("test", 2)):
        for group_number in range(group_count):
            group_id = f"{split}-{group_number}"
            for label in labels:
                records.append(
                    ManifestRecord(
                        path=f"{split}/{label}/{group_number}.jpg",
                        label=label,
                        split=split,
                        group_id=group_id,
                    )
                )

    selected = limit_records_per_class(records, labels, max_per_class=4, seed=7)
    class_counts = Counter(record.label for record in selected)
    split_class_counts = Counter((record.split, record.label) for record in selected)
    group_splits: dict[str, set[str]] = {}
    group_labels: dict[str, set[str]] = {}
    for record in selected:
        group_splits.setdefault(record.group_id, set()).add(record.split)
        group_labels.setdefault(record.group_id, set()).add(record.label)

    expected_labels = set(labels)
    assert class_counts == {"real": 4, "ai_generated": 4}
    assert split_class_counts == {
        ("train", "real"): 2,
        ("train", "ai_generated"): 2,
        ("val", "real"): 1,
        ("val", "ai_generated"): 1,
        ("test", "real"): 1,
        ("test", "ai_generated"): 1,
    }
    assert all(len(splits) == 1 for splits in group_splits.values())
    assert all(pair_labels == expected_labels for pair_labels in group_labels.values())
    assert limit_records_per_class(records, labels, max_per_class=4, seed=7) == selected


def test_mlp_head_checkpoint_loads_and_gradcam_flows_through_backbone(
    tmp_path: Path,
) -> None:
    cfg = load_config(
        ROOT / "ml/configs/experiments/cifake_light.yaml",
        overrides=[
            "model.pretrained=false",
            "data.image_size=64",
            "train.run_name=gradcam_smoke",
        ],
    )
    model = build_model_from_config(cfg).cpu().eval()
    assert not model.training
    assert all(
        parameter.requires_grad
        for parameter in model.get_classifier().parameters()
    )
    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if not name.startswith("classifier.")
    )
    path = save_checkpoint(
        tmp_path / "best.pt",
        model,
        cfg,
        epoch=1,
        metrics={"val_loss": 0.5},
    )
    loaded = load_checkpoint(path, torch.device("cpu"))
    layer, layer_name = resolve_target_layer(loaded.model)

    with GradCAM(loaded.model, layer, layer_name) as gradcam:
        result = gradcam(torch.rand(1, 3, 64, 64))

    assert loaded.model.get_classifier().__class__.__name__ == "Sequential"
    assert result.heatmap.shape == (64, 64)
    assert result.probabilities.shape == (2,)
