# VeriScan AI

An image-forensics screening app: upload a photo and run two independent
detectors — **real / AI-generated** (CIFAKE) and **authentic / manipulated**
(CASIA 2.0) — each with its own probabilities and Grad-CAM heatmap, plus
metadata and a downloadable PDF report.

Built for an ANN & Deep Learning course project. **All detection comes from
models trained in this repository** — no paid AI APIs, no third-party classifier
endpoints.

> **This is a screening tool, not a forensic verdict.** A prediction is a
> probabilistic pattern match against the training data. It does not prove that
> an image is real, AI-generated or manipulated. Every surface of the app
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
 image upload →  │ Shared image + metadata read │
                 └──────────────────────────────┘
                      │                   │
       CIFAKE detector│                   │CASIA 2.0 detector
      real / AI-made  ▼                   ▼ authentic / manipulated
              probabilities + CAM   probabilities + CAM
 image file  →   PIL EXIF/XMP/text analysis → weak metadata indicators
                                                             │
                     FastAPI job store ← prediction + heatmap + metadata
                                                             │
                                     Next.js UI ← JSON + PNG + PDF report
```

Each checkpoint has its own binary `data.class_names` order, fixed across
training and inference:

| Detector | Dataset | Classes |
| --- | --- | --- |
| `ai_generated` | CIFAKE | `real`, `ai_generated` |
| `manipulated` | CASIA 2.0 | `authentic`, `manipulated` |

These are separate estimates, not mutually exclusive outcomes; an image may
be AI-generated and manipulated.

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
│   │   ├── transforms.py         # training, eval and feature-extraction transforms
│   │   ├── features/             # cached pooled features (git-ignored)
│   │   └── image.py              # RGB loading/resizing helpers
│   ├── datasets/                 # your data (git-ignored; see datasets/README.md)
│   ├── models/
│   │   ├── factory.py            # timm model factory + checkpoint save/load
│   │   ├── checkpoints/          # generated runs (git-ignored)
│   │   └── logs/
│   ├── train/
│   │   ├── train.py              # CLI training entry point
│   │   ├── train_light.py        # frozen EfficientNet features + CPU ANN head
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

Prepare CIFAKE and CASIA 2.0 data (see
[`ml/datasets/README.md`](ml/datasets/README.md)), then build a manifest for
each detector:

```
ml/data/raw/cifake/
├── train/FAKE/
├── train/REAL/
└── test/{FAKE,REAL}/

ml/data/raw/casia2/CASIA2/
├── Au/
└── Tp/
```

The CIFAKE builder maps source folders `FAKE`/`REAL` to the detector labels
`ai_generated`/`real`; the CASIA builder writes `authentic`/`manipulated`.

```bash
python -m ml.data.build_manifest \
  --config ml/configs/experiments/cifake_efficientnet_b0.yaml
python -m ml.data.build_casia_manifest \
  --config ml/configs/experiments/casia2_cnn.yaml
```

Both commands write the manifests expected by their corresponding training
config and print per-split/per-class counts.

### 3. Train

```bash
python -m ml.train.train --config ml/configs/experiments/cifake_efficientnet_b0.yaml
python -m ml.train.train --config ml/configs/experiments/casia2_cnn.yaml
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

To evaluate your own images with the same configured detectors and inference
preprocessing as the API, place them under
`data/my_test/{real_unedited,ai_generated,edited,filtered}/` and run:

```bash
python -m ml.eval.eval_folder
```

This writes `reports/my_test_predictions.csv` and
`reports/my_test_summary.md`. The private image folder is git-ignored.

### 5. Run the API

```bash
uvicorn backend.app.main:app --reload --port 8000
```

- Swagger UI: <http://localhost:8000/docs>
- Health: <http://localhost:8000/api/v1/health>

The API reads the detector-specific default paths from those configs. Override
either independently when needed:

```bash
VERISCAN_AI_CHECKPOINT=ml/models/checkpoints/cifake_efficientnet_b0/best.pt \
VERISCAN_MANIP_CHECKPOINT=ml/models/checkpoints/casia2_cnn/best.pt \
uvicorn backend.app.main:app --reload --port 8000
```

The AI-generated detector defaults to area-downscaling to 32×32 before its
224×224 linear resize. The manipulation detector defaults to the CASIA
JPEG-compression transform (quality 70–95) followed by a direct 224×224 resize,
without padding. Override these per detector with
`VERISCAN_AI_PRE_DOWNSCALE_SIZE`, `VERISCAN_MANIP_PRE_DOWNSCALE_SIZE`,
`VERISCAN_AI_JPEG_RECOMPRESSION`, or `VERISCAN_MANIP_JPEG_RECOMPRESSION`.
Feature extraction and API inference use the same image-seeded compression
quality for CASIA.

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

| Detector class | Dataset | Notes |
| --- | --- | --- |
| `real` / `ai_generated` | CIFAKE | Light EfficientNet training resizes native 32×32 images to 224px; the MLP baseline stays at 32px |
| `authentic` / `manipulated` | CASIA v2.0 | Splicing/copy-move/inpainting; group source/manipulation pairs in one split |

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
| `data.max_per_class` | 0 | Maximum examples per class for light training; CIFAKE config uses 5,000, 0 keeps all |
| `data.class_names` | `real`, `ai_generated` by default | Detector experiment configs provide their own binary classes |
| `data.val_fraction` / `test_fraction` | 0.15 / 0.15 | Used only by the manifest builder |
| `model.name` | `efficientnet_b0` | Any timm CNN |
| `model.pretrained` | `true` | ImageNet transfer learning |
| `model.freeze_backbone` | `false` | Freezes backbone weights; light training learns only its ANN head |
| `model.head_type` | `linear` | `mlp` selects the light trainer's ANN head |
| `model.head_hidden_dim` | 256 | Hidden width for an MLP head |
| `train.monitor` | `macro_f1` | Also `val_loss` |
| `train.class_weights` | `balanced` | Inverse-frequency CE weights |
| `train.amp` | `true` | fp16 autocast on CUDA only |
| `explain.alpha` | 0.45 | Heatmap blend strength |
| `inference.device` | `auto` | `auto`, `cpu`, `cuda`, `mps` |

The backend uses separate configs/checkpoints and accepts
`VERISCAN_AI_CONFIG_PATH`, `VERISCAN_AI_CHECKPOINT`,
`VERISCAN_MANIP_CONFIG_PATH`, and `VERISCAN_MANIP_CHECKPOINT`, plus
`VERISCAN_REPORTS_DIR`, `VERISCAN_CORS_ORIGINS`, and `VERISCAN_LOG_LEVEL`.
Each detector's decision threshold defaults to `0.70` and can be set with
`VERISCAN_AI_THRESHOLD` or `VERISCAN_MANIP_THRESHOLD` (values from 0 to 1).
Below the threshold, that detector returns `label: "uncertain"` while preserving
its class probabilities and top-class confidence.

---

## Training and evaluation

### Lightweight CPU training

The lightweight trainer is CPU-only: it loads a frozen, eval-mode pretrained
EfficientNet-B0, extracts pooled features once, caches them in
`ml/data/features/<run_name>.npz`, and trains only a small ANN head with AdamW,
balanced class weights, and validation-loss early stopping. It writes the
checkpoint to `ml/models/checkpoints/<run_name>/best.pt` and metrics/plots to
`reports/<run_name>/`. This workflow requires no GPU or hosted notebook; the
pretrained weights are downloaded from timm on the first run if not cached.

Build detector-specific manifests once. The trainer consumes the supplied
manifest as-is and never resplits data or separates records with the same
`group_id`:

```bash
python -m ml.data.build_manifest --config ml/configs/experiments/cifake_light.yaml
python -m ml.data.build_casia_manifest --config ml/configs/experiments/casia2_light.yaml
```

Then train either detector:

```bash
python -m ml.train.train_light --config ml/configs/experiments/cifake_light.yaml
python -m ml.train.train_light --config ml/configs/experiments/casia2_light.yaml
```

CIFAKE uses 224px inputs and defaults to at most 5,000 samples per class;
CASIA keeps its compression-normalization transform on for every split and uses
all samples by default. Override `data.max_per_class` to cap a run (for example
`--set data.max_per_class=200`). The cap is applied across splits while
preserving each manifest split and keeping each group intact.

The raw-pixel CIFAKE MLP baseline remains available and can also be run on CPU:

```bash
python -m ml.train.train --config ml/configs/experiments/cifake_mlp.yaml --device cpu
```

### Existing full-model trainer

The original trainer remains available for full-model training and optional
experiments. Its checkpoints continue to store the backbone name, class order
and training resolution, so inference cannot silently use the wrong
preprocessing.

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
| GET | `/health` | Liveness and loaded/unavailable status per detector |
| GET | `/model` | Backbone, checkpoint, resolution and metrics per detector |
| POST | `/predictions` | Upload an image (multipart field `file`) |
| GET | `/predictions/{job_id}` | Re-read the stored prediction JSON |
| GET | `/predictions/{job_id}/report` | PDF report (generated lazily) |
| GET | `/predictions/{job_id}/heatmap/{detector}` | Detector-specific Grad-CAM overlay PNG |
| GET | `/predictions/{job_id}/preview` | Downscaled original PNG |

```bash
curl -X POST http://localhost:8000/api/v1/predictions \
  -F "file=@/path/to/image.jpg"
```

Trimmed response:

```json
{
  "job_id": "f3c9...",
  "detectors": {
    "ai_generated": {
      "status": "loaded",
      "label": "ai_generated",
      "confidence": 0.91,
      "threshold": 0.70,
      "probabilities": [
        {"label": "real", "probability": 0.09},
        {"label": "ai_generated", "probability": 0.91}
      ],
      "heatmap_url": "/api/v1/predictions/f3c9.../heatmap/ai_generated"
    },
    "manipulated": {
      "status": "unavailable",
      "label": null,
      "confidence": null,
      "threshold": 0.70,
      "probabilities": [],
      "heatmap_url": null
    }
  },
  "report_url": "/api/v1/predictions/f3c9.../report",
  "metadata": {"format": "PNG", "has_exif": false, "hints": [], "observations": ["..."]},
  "limitations": ["This is a screening estimate ..."],
  "disclaimer": "VeriScan AI is a university research prototype ..."
}
```

Uploads are validated by actually decoding them (format whitelist: JPEG, PNG,
WEBP, BMP, TIFF) and capped at `inference.max_upload_mb` (default 10 MB). Job
artifacts live in `reports/<job_id>/` (`source.bin`, `preview.png`,
`ai_generated_heatmap.png`, `manipulated_heatmap.png` when available,
`prediction.json`, `report.pdf`). Missing checkpoints mark only that detector
unavailable; the other detector can still return a result. They contain user uploads —
delete them as needed; they are git-ignored.

---

## Frontend

Next.js App Router + Tailwind CSS v4. Configure the backend URL in
`frontend/.env.local`:

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```

The UI shows both detector results and their own Grad-CAM panels, metadata
findings with a "weak, editable signals" badge, model/training context, the
limitation list, and a PDF download button. No client-side model runs — everything is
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
6. Start the API with `VERISCAN_AI_CHECKPOINT=...` and
   `VERISCAN_MANIP_CHECKPOINT=...` (plus matching config paths if changed).

Use `--set` overrides instead of editing YAML so the same experiment file works
locally and in the cloud. On Kaggle, enable a GPU accelerator and run the same
commands from a notebook cell.

---

## Interview notes: design decisions

Being able to defend these is more valuable than a slightly higher accuracy:

- **Transfer learning:** ImageNet features transfer well to texture/compression
  artifacts. The light pipeline freezes the backbone and learns a compact ANN
  head; the original trainer can still fine-tune the full CNN.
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
- Softmax confidence is uncalibrated; read both binary distributions.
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
| A detector is `unavailable` | Train its checkpoint or set its detector-specific `VERISCAN_*_CHECKPOINT` |
| A Grad-CAM layer cannot be resolved | Use a CNN backbone or set `explain.target_layer` to a 4-D feature module |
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
