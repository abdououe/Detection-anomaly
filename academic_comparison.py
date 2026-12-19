from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from anomaly_models import (
    calibrate_thresholds,
    evaluate_public_test,
    load_scorer,
    normal_image_paths,
)


CATEGORIES = ("can", "fabric", "sheet_metal")
MODELS = ("classical", "autoencoder", "patchcore")


def artifact_paths(category: str, model: str, artifacts_root: Path) -> Path:
    category_root = artifacts_root / "categories" / category
    if model == "classical":
        candidates = (
            category_root / "classical_pipeline_v2.pt",
            category_root / "classical.pt",
        )
    elif model == "autoencoder":
        candidates = (category_root / "autoencoder_20epochs.pt",)
    else:
        candidates = (category_root / "patchcore.pt",)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Artefact introuvable pour {category}/{model}: {candidates}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Comparaison académique reproductible des trois modèles."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/academic_three_model_comparison.json"),
    )
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    data_root = (base / args.data_root).resolve() if not args.data_root.is_absolute() else args.data_root
    artifacts_root = (
        (base / args.artifacts_root).resolve()
        if not args.artifacts_root.is_absolute()
        else args.artifacts_root
    )
    output = (base / args.output).resolve() if not args.output.is_absolute() else args.output

    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = {
        "protocol": (
            "Existing per-category models; threshold recalibrated at the 95th percentile "
            "of validation/good scores; test_public evaluated once."
        ),
        "seed": 42,
        "image_score": "top_0.001_mean",
        "categories": {},
    }

    for category in CATEGORIES:
        dataset_root = data_root / category
        category_report: dict[str, object] = {"models": {}}
        for model in MODELS:
            artifact = artifact_paths(category, model, artifacts_root)
            started = time.perf_counter()
            scorer = load_scorer(model, artifact)
            validation_paths = normal_image_paths(dataset_root, split="validation")
            thresholds = calibrate_thresholds(scorer, validation_paths)
            result = evaluate_public_test(scorer, dataset_root, thresholds)
            elapsed = round(time.perf_counter() - started, 2)
            category_report["models"][model] = {
                "artifact": str(artifact),
                "threshold": thresholds,
                "elapsed_seconds": elapsed,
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
                f"[{category}/{model}] AUROC={result['image_auroc']:.4f} "
                f"precision={result['precision']:.4f} recall={result['recall']:.4f}",
                flush=True,
            )
        report["categories"][category] = category_report

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "category",
                "model",
                "artifact",
                "image_auroc",
                "precision",
                "recall",
                "image_f1",
                "pixel_auroc_sampled",
                "false_positives",
                "false_negatives",
                "sample_count",
                "elapsed_seconds",
            )
        )
        for category, category_report in report["categories"].items():
            for model, metrics in category_report["models"].items():
                writer.writerow(
                    (
                        category,
                        model,
                        metrics["artifact"],
                        metrics["image_auroc"],
                        metrics["precision"],
                        metrics["recall"],
                        metrics["image_f1"],
                        metrics["pixel_auroc_sampled"],
                        metrics["false_positives"],
                        metrics["false_negatives"],
                        metrics["sample_count"],
                        metrics["elapsed_seconds"],
                    )
                )

    print(f"Report: {output}")
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
