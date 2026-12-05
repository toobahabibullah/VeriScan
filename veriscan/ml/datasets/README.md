# Datasets

Image data is **not** committed. This folder is the default `paths.data_root` and
is git-ignored except for this file.

## Expected layout

```
ml/datasets/
├── authentic/
│   └── **/*.jpg|jpeg|png|webp|bmp|tif|tiff
├── ai_generated/
│   └── **/*.jpg|jpeg|png|webp|bmp|tif|tiff
└── manipulated/
    └── **/*.jpg|jpeg|png|webp|bmp|tif|tiff
```

Subfolders are allowed. `ml.data.build_manifest` scans recursively and stores
each image's path relative to this root.

## Suggested public sources

Check every license before use; many research datasets are for non-commercial
academic work only. Do not redistribute raw datasets with this repo.

| Class | Sources | Caution |
| --- | --- | --- |
| authentic | COCO 2017 (cocodataset.org), RAISE (loki.disi.unitn.it/RAISE), Unsplash (Unsplash license), personal camera photos | Include screenshots/phone photos if your deployment expects them |
| ai_generated | GenImage (github.com/GenImage-Dataset/GenImage), DiffusionDB (poloclub.github.io/diffusiondb), CIFAKE (Kaggle) | CIFAKE is 32×32; upsampling to 224 removes forensic cues. Mix generator families |
| manipulated | CASIA v2.0, IMD2020 (staff.utia.cas.cz/novozada/db), DEFACTO (defactodataset.github.io) | Splicing vs copy-move vs inpainting are different artifacts; track them in the `source` column |

## Preventing leakage

`group_id` puts related images in the same split. Leakage sources:

- An original and its manipulated variants (same scene).
- Consecutive frames from a video.
- Augmented copies of one image.
- Multiple crops of the same source.

For pair-based manipulation datasets, generate the CSV yourself with explicit
`group_id` values (e.g. the original image stem) rather than relying on the
default `--group-strategy stem`, which treats every file as its own group.

Quick check after building a manifest:

```bash
python - <<'PY'
from ml.config import load_config
from ml.data.manifest import load_manifest, find_group_leaks

cfg = load_config("ml/configs/experiments/efficientnet_b0.yaml")
records = load_manifest(cfg.resolve_paths().manifest, cfg.data.class_names)
print("groups spanning splits:", len(find_group_leaks(records)))
PY
```

## Balance and diversity checklist

- [ ] Roughly balanced classes (or accept imbalance and rely on macro-F1 + weights)
- [ ] Multiple generators for `ai_generated` (diffusion, GAN, Midjourney-style)
- [ ] Multiple manipulation types for `manipulated`
- [ ] Similar format/quality distributions across classes (avoid a PNG-vs-JPEG shortcut)
- [ ] A held-out test set from a **different source** for an honest generalisation number
- [ ] No duplicate or near-duplicate images across splits
