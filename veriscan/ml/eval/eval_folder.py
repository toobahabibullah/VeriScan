"""Evaluate private folder-organized images through the application inference path.

Run from the repository root:

    python -m ml.eval.eval_folder
"""

from __future__ import annotations

import argparse
import csv
import logging
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from backend.app.dependencies import get_inference_service
from backend.services.inference import InferenceService
from ml.config import PROJECT_ROOT

LOGGER = logging.getLogger("veriscan.eval_folder")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
FOLDERS = ("real_unedited", "ai_generated", "edited", "filtered")
CSV_FIELDS = (
    "file",
    "folder",
    "ai_label",
    "ai_prob_ai",
    "manip_label",
    "manip_prob_manipulated",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate labeled image folders with the configured VeriScan detectors."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "my_test",
        help="Root containing real_unedited, ai_generated, edited and filtered folders.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "reports" / "my_test_predictions.csv",
        help="CSV output path.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "reports" / "my_test_summary.md",
        help="Markdown summary output path.",
    )
    return parser.parse_args()


def _image_paths(folder: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.as_posix().lower(),
    )


def _probability(detector: Any, label: str) -> float:
    for item in detector.probabilities:
        if item.label == label:
            return item.probability
    raise ValueError(f"Detector {detector.name} did not return probability for {label!r}")


def _check_loaded(service: InferenceService) -> None:
    statuses = service.load()
    unavailable = {
        name: info.get("unavailable_reason") or "checkpoint unavailable"
        for name, info in statuses.items()
        if not info.get("loaded")
    }
    if unavailable:
        details = "; ".join(f"{name}: {reason}" for name, reason in unavailable.items())
        raise RuntimeError(f"Both detectors must be loaded to evaluate folders: {details}")


def _detector_counts(
    rows: Sequence[dict[str, Any]],
    *,
    detector_label_field: str,
    truth_by_folder: dict[str, str],
) -> dict[str, int | float | None]:
    counts: Counter[str] = Counter()
    for row in rows:
        predicted = row[detector_label_field]
        if predicted == "uncertain":
            counts["uncertain"] += 1
        elif predicted == truth_by_folder[row["folder"]]:
            counts["correct"] += 1
        else:
            counts["wrong"] += 1

    total = sum(counts.values())
    decisive = counts["correct"] + counts["wrong"]
    return {
        "total": total,
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "uncertain": counts["uncertain"],
        "accuracy_excluding_uncertain": (
            counts["correct"] / decisive if decisive else None
        ),
        "accuracy_uncertain_wrong": counts["correct"] / total if total else None,
    }


def _percent(value: int | float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def build_summary(rows: Sequence[dict[str, Any]]) -> str:
    ai_rows = [row for row in rows if row["folder"] in {"real_unedited", "ai_generated"}]
    edited_rows = [row for row in rows if row["folder"] in {"real_unedited", "edited"}]
    filtered_rows = [row for row in rows if row["folder"] in {"real_unedited", "filtered"}]

    ai = _detector_counts(
        ai_rows,
        detector_label_field="ai_label",
        truth_by_folder={"real_unedited": "real", "ai_generated": "ai_generated"},
    )
    edited = _detector_counts(
        edited_rows,
        detector_label_field="manip_label",
        truth_by_folder={"real_unedited": "authentic", "edited": "manipulated"},
    )
    filtered = _detector_counts(
        filtered_rows,
        detector_label_field="manip_label",
        truth_by_folder={"real_unedited": "authentic", "filtered": "manipulated"},
    )

    def table_row(name: str, counts: dict[str, int | float | None]) -> str:
        return (
            f"| {name} | {counts['total']} | {counts['correct']} | {counts['wrong']} "
            f"| {counts['uncertain']} | {_percent(counts['accuracy_excluding_uncertain'])} "
            f"| {_percent(counts['accuracy_uncertain_wrong'])} |"
        )

    lines = [
        "# Private test-folder evaluation",
        "",
        "Predictions use the app-configured checkpoints, preprocessing and uncertainty thresholds.",
        "Accuracy excluding uncertain is correct / (correct + wrong); uncertain cases are excluded.",
        "Accuracy counting uncertain as wrong is correct / all images.",
        "",
        "| Detector / comparison | Images | Correct | Wrong | Uncertain | Accuracy excluding uncertain | Accuracy, uncertain wrong |",
        "|---|---:|---:|---:|---:|---:|---:|",
        table_row("AI-generated: real_unedited vs ai_generated", ai),
        table_row("Manipulation: real_unedited vs edited", edited),
        table_row("Manipulation: real_unedited vs filtered", filtered),
        "",
        "The edited and filtered comparisons are reported separately; both folders are treated as manipulated.",
        "Folders are ground-truth labels, not detector predictions.",
    ]
    return "\n".join(lines) + "\n"


def evaluate_folder(
    input_dir: Path,
    csv_path: Path,
    summary_path: Path,
    *,
    service: InferenceService | None = None,
) -> tuple[list[dict[str, Any]], str]:
    input_dir = input_dir.resolve()
    missing_folders = [
        name for name in FOLDERS if not (input_dir / name).is_dir()
    ]
    if missing_folders:
        raise FileNotFoundError(
            f"Missing required image folder(s) under {input_dir}: "
            + ", ".join(missing_folders)
        )

    image_records = [
        (folder, path)
        for folder in FOLDERS
        for path in _image_paths(input_dir / folder)
    ]
    if not image_records:
        raise ValueError(f"No supported images found under {input_dir}")

    inference_service = service or get_inference_service()
    _check_loaded(inference_service)

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="veriscan-folder-eval-") as temp_root:
        for index, (folder, path) in enumerate(image_records):
            job_dir = Path(temp_root) / str(index)
            job_dir.mkdir()
            try:
                prediction = inference_service.predict(path, job_dir)
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(f"Could not evaluate image {path}: {exc}") from exc
            ai_result = prediction.detectors["ai_generated"]
            manip_result = prediction.detectors["manipulated"]
            rows.append(
                {
                    "file": path.relative_to(input_dir).as_posix(),
                    "folder": folder,
                    "ai_label": ai_result.label or ai_result.status,
                    "ai_prob_ai": _probability(ai_result, "ai_generated"),
                    "manip_label": manip_result.label or manip_result.status,
                    "manip_prob_manipulated": _probability(
                        manip_result, "manipulated"
                    ),
                }
            )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = build_summary(rows)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary, encoding="utf-8")
    return rows, summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    try:
        rows, summary = evaluate_folder(args.input_dir, args.csv, args.summary)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(summary, end="")
    print(f"\nPredictions CSV: {args.csv}")
    print(f"Summary: {args.summary}")
    print(f"Evaluated {len(rows)} image(s).")


if __name__ == "__main__":
    main()
