from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps

from anomaly_models import (
    calibrate_thresholds,
    evaluate_public_test,
    normal_image_paths,
    train_scorer,
)


CATEGORIES = ("can", "fabric", "sheet_metal")


def augment_normal(source: Path, target: Path, seed: int) -> None:
    rng = random.Random(seed)
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        if rng.random() < 0.5:
            image = ImageOps.mirror(image)
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.92, 1.08))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.94, 1.06))
        angle = rng.uniform(-2.0, 2.0)
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
        image.save(target, quality=95)


def synthetic_defect(image: Image.Image, rng: random.Random) -> Image.Image:
    result = image.convert("RGB").copy()
    draw = cv2.cvtColor(np.asarray(result), cv2.COLOR_RGB2BGR)
    height, width = draw.shape[:2]
    thickness = max(2, min(height, width) // 100)
    color = (20, 20, 20)
    if rng.random() < 0.5:
        cv2.line(
            draw,
            (rng.randrange(width), rng.randrange(height)),
            (rng.randrange(width), rng.randrange(height)),
            color,
            thickness,
        )
    else:
        center = (rng.randrange(width), rng.randrange(height))
        radius = max(3, min(height, width) // rng.randint(30, 80))
        cv2.circle(draw, center, radius, color, -1)
    return Image.fromarray(cv2.cvtColor(draw, cv2.COLOR_BGR2RGB))


def prepare_augmented_root(source_root: Path, temporary_root: Path) -> Path:
    train_good = temporary_root / "train" / "good"
    train_good.mkdir(parents=True)
    paths = normal_image_paths(source_root)
    for index, source in enumerate(paths):
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.save(train_good / f"{index:05d}_original.png")
        augment_normal(source, train_good / f"{index:05d}_aug.png", index + 2026)
    return temporary_root


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/optimization_comparison.json"))
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    data_root = args.data_root.resolve() if args.data_root.is_absolute() else (base / args.data_root).resolve()
    output = args.output.resolve() if args.output.is_absolute() else (base / args.output).resolve()
    torch.set_num_threads(min(4, torch.get_num_threads()))

    report: dict[str, object] = {"variants": ("baseline", "augmented"), "categories": {}}
    for category in CATEGORIES:
        source_root = data_root / category
        category_report: dict[str, object] = {}
        for variant in ("baseline", "augmented"):
            started = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix=f"patchcore_{category}_{variant}_") as temporary:
                temporary_root = Path(temporary)
                if variant == "augmented":
                    train_root = prepare_augmented_root(source_root, temporary_root)
                else:
                    train_root = source_root
                artifact = temporary_root / f"{category}_{variant}_patchcore.pt"
                print(f"[{category}/{variant}] training...", flush=True)
                scorer = train_scorer(
                    "patchcore",
                    train_root,
                    artifact,
                    memory_seed=42,
                )
                thresholds = calibrate_thresholds(
                    scorer,
                    normal_image_paths(source_root, split="validation"),
                )
                result = evaluate_public_test(scorer, source_root, thresholds)
                elapsed = round(time.perf_counter() - started, 2)
                category_report[variant] = {
                    "elapsed_seconds": elapsed,
                    "threshold": thresholds,
                    "image_auroc": result["image_auroc"],
                    "precision": result["precision"],
                    "recall": result["recall"],
                    "image_f1": result["image_f1"],
                    "pixel_auroc_sampled": result["pixel_auroc_sampled"],
                    "false_positives": result["false_positives"],
                    "false_negatives": result["false_negatives"],
                    "sample_count": result["sample_count"],
                }
                print(
                    f"[{category}/{variant}] AUROC={result['image_auroc']:.4f} "
                    f"precision={result['precision']:.4f} recall={result['recall']:.4f}",
                    flush=True,
                )
        report["categories"][category] = category_report

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("category", "variant", "image_auroc", "precision", "recall", "image_f1", "false_positives", "false_negatives", "elapsed_seconds"))
        for category, variants in report["categories"].items():
            for variant, metrics in variants.items():
                writer.writerow((category, variant, metrics["image_auroc"], metrics["precision"], metrics["recall"], metrics["image_f1"], metrics["false_positives"], metrics["false_negatives"], metrics["elapsed_seconds"]))
    print(f"Report: {output}")
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
