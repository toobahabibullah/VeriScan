# VeriScan AI

An image-forensics screening app: upload a photo and get a three-class estimate
(**authentic-like / AI-generated / manipulated**), a confidence distribution, a
Grad-CAM heatmap, a metadata summary and a downloadable PDF report.

Built for an ANN & Deep Learning course project. **All detection comes from
models trained in this repository** — no paid AI APIs, no third-party classifier
endpoints.

> **This is a screening tool, not a forensic verdict.** A prediction is a
> probabilistic pattern match against the training data. It does not prove that
> an image is authentic, AI-generated or manipulated. Every surface of the app
> (API response, UI, PDF) repeats this limitation.

---

## Contents

- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Quickstart](#quickstart)
- [Datasets](#datasets)
- [Configuration system](#configuration-system)
- [Training and evaluation](#training-and-evaluation)
- [API](#api)
- [Frontend](#frontend)
- [Google Colab / Kaggle](#google-colab--kaggle)
- [Interview notes: design decisions](#interview-notes-design-decisions)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)

---

## How it works

```
                 ┌──────────────────────────────┐
 image upload →  │ Albumentations preprocessing │ → timm CNN (fine-tuned)
                 └──────────────────────────────┘            │
                                                             ├─ softmax → 3 probabilities
                                                             └─ Grad-CAM hook → heatmap
 image file  →   PIL EXIF/XMP/text analysis → weak metadata indicators
                                                             │
                     FastAPI job store ← prediction + heatmap + metadata
                                                             │
                                     Next.js UI ← JSON + PNG + PDF report
```

Classes are fixed by `data.class_names` and must keep the same order across
training, checkpoints and inference:

| Index | Label | Meaning |
| --- | --- | --- |
| 0 | `authentic` | Camera/edited photo with no generation or manipulation cues the model learned |
| 1 | `ai_generated` | Fully synthetic content (diffusion/GAN generators) |
| 2 | `manipulated` | Real image with inserted/removed/altered regions (splicing, copy-move, inpainting) |

The classes overlap in reality (an AI image can also be edited). Treat the
output as three competing hypotheses, not three exclusive truths.

---

## Repository layout

```
veriscan/
├── ml/
│   ├── config.py                 # typed YAML config loader (extends + CLI overrides)
│   ├── configs/
│   │   ├── base.yaml             # all hyperparameters with explanations
│   │   └── experiments/          # small files that extend base.yaml
│   ├── data/
│   │   ├── manifest.py           # CSV manifest validation, grouped stratified splits
│   │   ├── build_manifest.py     # CLI: class folders → manifest.csv
│   │   ├── dataset.py            # torch Dataset + DataLoader helpers
│   │   ├── transforms.py         # deliberately mild Albumentations pipelines
│   │   └── image.py              # RGB loading/resizing helpers
│   ├── datasets/                 # your data (git-ignored; see datasets/README.md)
│   ├── models/
│   │   ├── factory.py            # timm model factory + checkpoint save/load
│   │   ├── checkpoints/          # generated runs (git-ignored)
│   │   └── logs/
│   ├── train/
│   │   ├── train.py              # CLI training entry point
│   │   ├── engine.py             # train/val loops, AMP, metrics
│   │   └── optim.py              # AdamW/SGD groups, warmup+cosine, class weights
│   ├── eval/
│   │   ├── evaluate.py           # CLI evaluation → metrics/report/confusion matrix
│   │   └── metrics.py            # shared metric computation
│   └── explain/
│       ├── gradcam.py            # Grad-CAM + target-layer heuristics
│       └── visualize.py          # heatmap overlay rendering
├── backend/
│   ├── app/                      # FastAPI app, settings, dependency wiring
│   ├── routers/                  # health, predictions, artifact downloads
│   ├── schemas/                  # Pydantic response models
│   └── services/                 # inference, metadata, PDF, job storage, limitations
├── frontend/                     # Next.js + Tailwind app (App Router)
├── notebooks/                    # dataset exploration + Colab/Kaggle training
├── reports/                      # per-job artifacts and eval outputs (git-ignored)
├── tests/                        # pytest smoke tests (config, manifest, metadata, PDF)
├── requirements.txt
└── .gitignore
```

---

## Quickstart

### 0. Prerequisites

- Python **3.10 – 3.14**
- Node.js **18.18+**
- ~6 GB free disk for the environment, checkpoints and reports
- No API keys required

### 1. Install

```bash
cd veriscan

python -m venv .venv

# Windows (Git Bash / PowerShell)
source .venv/Scripts/activate      # PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

# CPU-only PyTorch first (much smaller download). Skip this on Colab/Kaggle,
# which already ship a CUDA build.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

For a CUDA build, follow <https://pytorch.org/get-started/locally/> first, then
`pip install -r requirements.txt`. All commands below are run **from
`veriscan/`** so the `ml` and `backend` packages are importable.

### 2. Add data and build a manifest

Put images in one folder per class (details and dataset suggestions in
[`ml/datasets/README.md`](ml/datasets/README.md)):

```
ml/datasets/
├── authentic/
├── ai_generated/
└── manipulated/
```

Then generate a grouped, stratified split:

```bash
python -m ml.data.build_manifest \
  --config ml/configs/experiments/efficientnet_b0.yaml
```

This writes `ml/data/manifests/dataset.csv` with `path,label,split,group_id,source`.
It prints per-split/per-class counts and warns about group leakage.

### 3. Train

```bash
python -m ml.train.train \
  --config ml/configs/experiments/efficientnet_b0.yaml
```

Artifacts land in `ml/models/checkpoints/<run_name>/`:

- `best.pt` — best validation macro-F1
- `last.pt` — most recent epoch
- `history.json` — per-epoch metrics
- `config_used.yaml` — exact resolved config

### 4. Evaluate

```bash
python -m ml.eval.evaluate \
  --config ml/configs/experiments/efficientnet_b0.yaml \
  --split test
```

Writes `reports/eval/<run>_test/`: `metrics.json`, `classification_report.txt`,
`confusion_matrix.png`, `misclassified.json`.

### 5. Run the API

```bash
uvicorn backend.app.main:app --reload --port 8000
```

- Swagger UI: <http://localhost:8000/docs>
- Health: <http://localhost:8000/api/v1/health>

If you trained a different run name, point the API at it:

```bash
VERISCAN_CONFIG_PATH=ml/configs/experiments/convnext_tiny.yaml \
VERISCAN_CHECKPOINT=ml/models/checkpoints/convnext_tiny_288/best.pt \
uvicorn backend.app.main:app --reload --port 8000
```

### 6. Run the web UI

```bash
cd frontend
cp .env.example .env.local        # sets NEXT_PUBLIC_API_BASE_URL
npm install
npm run dev
```

Open <http://localhost:3000>, upload an image, wait for the estimate, inspect the
heatmap/metadata, and download the PDF.

### 7. Verify your installation

```bash
pytest                            # config, manifest, metadata, PDF tests
curl http://localhost:8000/api/v1/health
```

A fast end-to-end smoke run (tiny model, one epoch) is documented in
[Troubleshooting](#troubleshooting).

---

## Datasets

Datasets are **not** included. Use public research sets and check each license
before redistributing. Suggested starting points (mix generators and cameras;
do not rely on one source):

| Class | Suggested public sources | Notes |
| --- | --- | --- |
| `authentic` | COCO 2017, RAISE, Unsplash (license), your own camera photos | Prefer diverse cameras, resolutions and JPEG qualities |
| `ai_generated` | GenImage (SD/Midjourney/ADM/BigGAN), DiffusionDB, CIFAKE | CIFAKE is 32×32 — upsampling destroys forensic cues; use it only for a pipeline test |
| `manipulated` | CASIA v2.0, IMD2020, DEFACTO | Splicing/copy-move/inpainting; keep original+mask pairs in the same split |

Practical recommendations:

- **Balance:** start with ~500–1,000 images per class to get the pipeline
  working, then scale to 3,000–5,000+ per class.
- **Resolution:** keep a mix; don't let one generator's 1024×1024 output
  dominate.
- **Compression is a shortcut.** Models happily learn "PNG vs JPEG" instead of
  forensics. Include similar formats/qualities across classes, and test
  cross-dataset.
- **Never split near-duplicates across train/val/test.** The manifest's
  `group_id` column exists for this. Use `--group-strategy parent` when each
  folder is one source scene, or write the CSV yourself with explicit group ids.
- **Cross-generator evaluation** (train on SD, test on Midjourney) is the most
  honest number you can report.

Manifest schema:

| Column | Required | Meaning |
| --- | --- | --- |
| `path` | yes | Image path relative to `paths.data_root`, forward slashes |
| `label` | yes | One of `data.class_names` |
| `split` | yes | `train`, `val` or `test` |
| `group_id` | yes | All records sharing it stay in the same split |
| `source` | no | Dataset/generator/editor name, useful for analysis |

---

## Configuration system

Everything is driven by YAML. `ml/configs/base.yaml` is the single source of
truth; experiment files extend it:

```yaml
# ml/configs/experiments/efficientnet_b0.yaml
extends: ../base.yaml

model:
  name: efficientnet_b0
train:
  run_name: efficientnet_b0_224
  batch_size: 32
```

Any value can be overridden from the CLI without editing files (values are
parsed as YAML, so booleans/numbers keep their type):

```bash
python -m ml.train.train \
  --config ml/configs/experiments/efficientnet_b0.yaml \
  --set train.epochs=5 \
  --set train.batch_size=16 \
  --set paths.manifest=/content/drive/MyDrive/veriscan/manifest.csv
```

Unknown keys and wrong types raise an error at load time (a typo cannot silently
fall back to a default). Relative paths resolve against `veriscan/`; absolute
paths are used as-is.

Key settings:

| Key | Default | Notes |
| --- | --- | --- |
| `data.image_size` | 224 | Training/eval resolution; checkpoints store it |
| `data.class_names` | 3 classes | Order defines class indices — never reorder after training |
| `data.val_fraction` / `test_fraction` | 0.15 / 0.15 | Used only by the manifest builder |
| `model.name` | `efficientnet_b0` | Any timm CNN |
| `model.pretrained` | `true` | ImageNet transfer learning |
| `model.freeze_backbone` | `false` | Linear-probe baseline when true |
| `train.monitor` | `macro_f1` | Also `val_loss` |
| `train.class_weights` | `balanced` | Inverse-frequency CE weights |
| `train.amp` | `true` | fp16 autocast on CUDA only |
| `explain.alpha` | 0.45 | Heatmap blend strength |
| `inference.checkpoint` | `null` | Defaults to `<checkpoints>/<run_name>/best.pt` |
| `inference.device` | `auto` | `auto`, `cpu`, `cuda`, `mps` |

The backend reads the same config plus environment overrides
(`VERISCAN_CONFIG_PATH`, `VERISCAN_CHECKPOINT`, `VERISCAN_REPORTS_DIR`,
`VERISCAN_CORS_ORIGINS`, `VERISCAN_LOG_LEVEL`).

---

## Training and evaluation

Default recipe (`efficientnet_b0`, 224 px, 20 epochs):

- ImageNet-pretrained timm backbone + fresh 3-way head.
- AdamW with no weight decay on biases/norms, linear warmup + cosine decay.
- Label smoothing 0.05, balanced class weights, gradient clipping, AMP.
- Model selection and early stopping on **validation macro-F1**.
- Checkpoints store the backbone name, class order and training resolution, so
  inference cannot silently use the wrong preprocessing.

Optional experiments:

```bash
# stronger backbone, 288 px
python -m ml.train.train --config ml/configs/experiments/convnext_tiny.yaml

# quick debugging run: 1 epoch, 2 batches, no pretrained download
python -m ml.train.train \
  --config ml/configs/experiments/efficientnet_b0.yaml \
  --set model.pretrained=false \
  --set data.image_size=64 \
  --set train.epochs=1 \
  --set train.batch_size=8 \
  --set data.num_workers=0 \
  --max-batches=2
```

Report your results with the dataset, split strategy and checkpoint metrics, e.g.
"macro-F1 0.87 on the held-out test split of CASIA+GenImage, trained on ...".
Do not present validation numbers as real-world accuracy.

---

## API

Base path: `/api/v1`.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness, model-loaded flag, device |
| GET | `/model` | Backbone, checkpoint, resolution, training metrics |
| POST | `/predictions` | Upload an image (multipart field `file`) |
| GET | `/predictions/{job_id}` | Re-read the stored prediction JSON |
| GET | `/predictions/{job_id}/report` | PDF report (generated lazily) |
| GET | `/predictions/{job_id}/heatmap` | Grad-CAM overlay PNG |
| GET | `/predictions/{job_id}/preview` | Downscaled original PNG |

```bash
curl -X POST http://localhost:8000/api/v1/predictions \
  -F "file=@/path/to/image.jpg"
```

Trimmed response:

```json
{
  "job_id": "f3c9...",
  "label": "ai_generated",
  "confidence": 0.91,
  "probabilities": [
    {"label": "ai_generated", "probability": 0.91},
    {"label": "authentic", "probability": 0.06},
    {"label": "manipulated", "probability": 0.03}
  ],
  "heatmap_url": "/api/v1/predictions/f3c9.../heatmap",
  "report_url": "/api/v1/predictions/f3c9.../report",
  "metadata": {"format": "PNG", "has_exif": false, "hints": [], "observations": ["..."]},
  "model": {"name": "efficientnet_b0", "image_size": 224, "loaded": true},
  "limitations": ["This is a screening estimate ..."],
  "disclaimer": "VeriScan AI is a university research prototype ..."
}
```

Uploads are validated by actually decoding them (format whitelist: JPEG, PNG,
WEBP, BMP, TIFF) and capped at `inference.max_upload_mb` (default 10 MB). Job
artifacts live in `reports/<job_id>/` (`source.bin`, `preview.png`,
`heatmap.png`, `prediction.json`, `report.pdf`). They contain user uploads —
delete them as needed; they are git-ignored.

---

## Frontend

Next.js App Router + Tailwind CSS v4. Configure the backend URL in
`frontend/.env.local`:

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```

The UI shows the verdict with an explicit "not proof of authenticity" label, the
full probability distribution, original vs Grad-CAM panels, metadata findings
with a "weak, editable signals" badge, model/training context, the limitation
list, and a PDF download button. No client-side model runs — everything is
served by your FastAPI backend.

---

## Google Colab / Kaggle

1. Upload the repo (or `git clone` it) to `/content/veriscan`.
2. Store data on Google Drive, e.g. `/content/drive/MyDrive/veriscan_data/`.
3. Open [`notebooks/02_train_colab.ipynb`](notebooks/02_train_colab.ipynb) and
   set `DATA_ROOT`, `CONFIG` and `MANIFEST` at the top.
4. Run the notebook: it installs requirements, builds the manifest, trains,
   evaluates and displays the metrics/confusion matrix.
5. Download `best.pt` (and `config_used.yaml`) from the run directory into your
   local `ml/models/checkpoints/<run_name>/`.
6. Start the API with `VERISCAN_CHECKPOINT=...` (and the matching
   `VERISCAN_CONFIG_PATH`).

Use `--set` overrides instead of editing YAML so the same experiment file works
locally and in the cloud. On Kaggle, enable a GPU accelerator and run the same
commands from a notebook cell.

---

## Interview notes: design decisions

Being able to defend these is more valuable than a slightly higher accuracy:

- **Transfer learning:** ImageNet features transfer well to texture/compression
  artifacts; fine-tuning the full CNN beats training from scratch on small
  datasets. `freeze_backbone` gives a linear-probe baseline.
- **Grouped stratified splits:** near-duplicate leakage is the most common
  silent inflation in media-forensics papers. `group_id` prevents it.
- **Macro-F1 selection:** class imbalance means accuracy can hide a model that
  ignores `manipulated`. Per-class recall is reported alongside.
- **Mild augmentation:** aggressive JPEG recompression/blur would erase the
  artifacts being classified. This is a domain-specific choice, not laziness.
- **Class weights + label smoothing:** stabilize training under imbalance and
  reduce overconfidence (partially; probabilities remain uncalibrated).
- **AMP + gradient clipping:** standard speed/stability practice; AMP is enabled
  only on CUDA.
- **Checkpoint metadata:** storing backbone, class order, resolution and metrics
  removes train/serve skew. Inference reuses the exact eval transform.
- **Grad-CAM target selection:** EfficientNet `conv_head`, ConvNeXt last stage,
  ResNet `layer4[-1]`, VGG/DenseNet last `features` block; override via
  `explain.target_layer`. Transformer outputs are token sequences — refused with
  a clear error rather than producing a meaningless CAM.
- **Metadata as weak evidence:** EXIF/XMP are user-editable; the report labels
  keyword matches as leads and never uses them to change the prediction.
- **Single-process model cache + lock:** weights load once; Grad-CAM's per-call
  hook state requires serializing forwards.

---

## Limitations and responsible use

The API, UI and PDF all render the same text from
`backend/services/limitations.py`:

- Screening estimate, **not proof** of authenticity, origin or tampering.
- Softmax confidence is uncalibrated; read all three probabilities.
- Metadata is trivially editable and often stripped; weak signal only.
- Grad-CAM is coarse and model-dependent, not a tampering mask.
- Performance drops on unseen generators, cameras, compression pipelines and
  editors.
- C2PA / Content Credentials are **not** verified in this version.
- Do not use the output as the sole basis for accusations, moderation or legal
  decisions.

Additional dataset caveats: label quality (AI vs heavily edited images is
fuzzy), generator bias (SD-family over-representation), resolution/compression
shortcuts, and temporal drift (new generators appear constantly). Re-evaluate
before deploying anywhere real.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: ml` | Run commands from `veriscan/`, not the repo parent |
| `pip install torch` downloads gigabytes | Install the CPU wheel first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |
| CUDA OOM during training | Lower `train.batch_size` or `data.image_size`; ConvNeXt at 288 px is heavy |
| `DataLoader worker ...` crash on Windows / notebook | Set `--set data.num_workers=0` |
| `503 No trained checkpoint` | Train first, or set `VERISCAN_CHECKPOINT` to `best.pt` |
| `GradCAMError` about token sequences | Use a CNN backbone or set `explain.target_layer` to a 4-D feature module |
| CORS error in browser | Set `VERISCAN_CORS_ORIGINS` to your frontend origin |
| `pretrained=True` fails offline | Use `--set model.pretrained=false` for a smoke run |
| Frontend cannot reach API | Check `frontend/.env.local` and that uvicorn is on port 8000 |
| Metrics look suspiciously high | Check group leakage warnings, format shortcuts, and test on a different source dataset |

---

## Roadmap

- Video support: frame sampling + temporal aggregation (later a video transformer).
- Probability calibration (temperature scaling) with reliability diagrams.
- C2PA / Content Credentials verification.
- Frequency-domain branch or noise-residual stream as an auxiliary signal.
- Cross-generator benchmark table in the repo.
- Docker Compose for API + frontend, and CI running the pytest suite.

---

## Credits

Backbones and pretrained weights via [timm](https://github.com/huggingface/pytorch-image-models);
training in PyTorch; explanations via Grad-CAM (Selvaraju et al., 2017). Datasets
remain under their original licenses and are not redistributed here. This project
is for academic/educational use.
