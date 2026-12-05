"""CLI: build a grouped, stratified manifest from a class-per-folder dataset.

Supported layouts include class-first:

    ml/datasets/
      authentic/      **/*.jpg|png|webp|...
      ai_generated/
      manipulated/

and split-first:

    ml/data/raw/cifake/
      train/FAKE/
      train/REAL/
      test/FAKE/
      test/REAL/

For split-first datasets, existing train/val/test directories are preserved;
when no validation directory exists, ``data.val_fraction`` is held out of train.

Run from the ``veriscan/`` directory:

    python -m ml.data.build_manifest \
        --config ml/configs/experiments/efficientnet_b0.yaml \
        --data-root /content/drive/MyDrive/veriscan_data

On Colab the data root is usually absolute; the manifest path defaults to
``paths.manifest`` from the config.
"""

from __future__ import annotations

import argparse
import logging
from ml.config import ConfigError, load_config
from ml.data.manifest import (
    ManifestError,
    build_manifest,
    count_missing_files,
    dataset_stats,
    find_group_leaks,
    load_manifest,
)

LOGGER = logging.getLogger("veriscan.manifest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a VeriScan dataset manifest.")
    parser.add_argument(
        "--config",
        required=True,
        help="YAML experiment config (used for class names, fractions and paths).",
    )
    parser.add_argument("--data-root", help="Override paths.data_root.")
    parser.add_argument("--out", help="Override the output CSV path.")
    parser.add_argument("--val", type=float, help="Override data.val_fraction.")
    parser.add_argument("--test", type=float, help="Override data.test_fraction.")
    parser.add_argument("--seed", type=int, help="Override the split seed.")
    parser.add_argument(
        "--group-strategy",
        choices=("stem", "parent"),
        default="stem",
        help="'stem' groups by filename; 'parent' groups by folder (see README).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Do not fail when manifest paths cannot be found on disk (dry runs).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    overrides = []
    if args.data_root:
        overrides.append(f"paths.data_root={args.data_root}")
    if args.out:
        overrides.append(f"paths.manifest={args.out}")
    if args.val is not None:
        overrides.append(f"data.val_fraction={args.val}")
    if args.test is not None:
        overrides.append(f"data.test_fraction={args.test}")
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")

    try:
        cfg = load_config(args.config, overrides=overrides)
    except ConfigError as exc:
        raise SystemExit(f"Config error: {exc}") from exc

    data_root = cfg.resolve_paths().data_root
    output_csv = cfg.resolve_paths().manifest

    LOGGER.info("Scanning %s", data_root)
    try:
        records = build_manifest(
            data_root=data_root,
            output_csv=output_csv,
            class_names=cfg.data.class_names,
            val_fraction=cfg.data.val_fraction,
            test_fraction=cfg.data.test_fraction,
            seed=cfg.seed,
            group_strategy=args.group_strategy,
        )
    except (ManifestError, ValueError) as exc:
        raise SystemExit(f"Manifest build failed: {exc}") from exc

    # Re-load through the validator so the written file is what training sees.
    records = load_manifest(output_csv, cfg.data.class_names)
    stats = dataset_stats(records, cfg.data.class_names)

    LOGGER.info("Wrote %s (%d images)", output_csv, len(records))
    for split in ("train", "val", "test"):
        counts = stats[split]
        total = sum(counts.values())
        per_class = ", ".join(f"{label}={count}" for label, count in counts.items())
        LOGGER.info("  %-5s %5d  (%s)", split, total, per_class)

    leaks = find_group_leaks(records)
    if leaks:
        LOGGER.warning(
            "%d group(s) span multiple splits; predictions will be optimistic. "
            "Fix group_id values before trusting the metrics.",
            len(leaks),
        )
    else:
        LOGGER.info("No group leakage detected.")

    missing = count_missing_files(records, data_root)
    if missing:
        LOGGER.error("%d manifest path(s) do not exist, e.g. %s", len(missing), missing[:5])
        if not args.allow_missing:
            raise SystemExit("Fix the data paths (or pass --allow-missing).")
    else:
        LOGGER.info("All manifest paths exist under %s", data_root)


if __name__ == "__main__":
    main()
