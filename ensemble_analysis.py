from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from anomaly_models import calibrate_thresholds, image_score, load_scorer, normal_image_paths, public_test_samples


def score_model(
    category: str,
    model_name: str,
    artifacts_root: Path,
    dataset_root: Path,
) -> tuple[list[int], list[float], list[float], list[float]]:
    root = artifacts_root / "categories" / category
    candidates = {
        "classical": (root / "classical_pipeline_v2.pt", root / "classical.pt"),
        "autoencoder": (root / "autoencoder_20epochs.pt",),
        "patchcore": (root / "patchcore.pt",),
    }[model_name]
    artifact = next(path for path in candidates if path.is_file())
    scorer = load_scorer(model_name, artifact)
    thresholds = calibrate_thresholds(scorer, normal_image_paths(dataset_root, split="validation"))
    labels, test_scores = [], []
    for sample in public_test_samples(dataset_root):
        with Image.open(sample.image_path) as image:
            score_map = scorer.predict_map(image)
        score = image_score(score_map)
        labels.append(sample.label)
        test_scores.append(score)

    validation_scores = []
    for path in normal_image_paths(dataset_root, split="validation"):
        with Image.open(path) as image:
            validation_scores.append(image_score(scorer.predict_map(image)))
    return labels, test_scores, validation_scores, thresholds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/ensemble_analysis.json"))
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    data_root = args.data_root.resolve() if args.data_root.is_absolute() else (base / args.data_root).resolve()
    artifacts_root = args.artifacts_root.resolve() if args.artifacts_root.is_absolute() else (base / args.artifacts_root).resolve()
    output = args.output.resolve() if args.output.is_absolute() else (base / args.output).resolve()

    report = {"method": "Simple normalized mean ensemble; public test reused.", "categories": {}}
    for category in ("can", "fabric", "sheet_metal"):
        dataset_root = data_root / category
        labels = None
        model_scores = {}
        for model_name in ("classical", "autoencoder", "patchcore"):
            sample_labels, test_scores, validation_scores, _ = score_model(
                category,
                model_name,
                artifacts_root,
                dataset_root,
            )
            labels = sample_labels
            validation_array = np.asarray(validation_scores)
            test_array = np.asarray(test_scores)
            minimum = float(validation_array.min())
            maximum = float(validation_array.max())
            model_scores[model_name] = (
                (test_array - minimum) / (maximum - minimum + 1e-12),
                (validation_array - minimum) / (maximum - minimum + 1e-12),
            )

        ensemble_test = np.mean([scores[0] for scores in model_scores.values()], axis=0)
        ensemble_validation = np.mean(
            [scores[1] for scores in model_scores.values()],
            axis=0,
        )
        ensemble_threshold = float(np.quantile(ensemble_validation, 0.95))
        ensemble_predictions = (ensemble_test >= ensemble_threshold).astype(int)
        labels_array = np.asarray(labels)
        tp = int(np.sum((ensemble_predictions == 1) & (labels_array == 1)))
        fn = int(np.sum((ensemble_predictions == 0) & (labels_array == 1)))
        fp = int(np.sum((ensemble_predictions == 1) & (labels_array == 0)))
        tn = int(np.sum((ensemble_predictions == 0) & (labels_array == 0)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report["categories"][category] = {
            "threshold": float(ensemble_threshold),
            "threshold_protocol": "95th percentile of normalized ensemble validation/good scores",
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
        }
        print(f"[{category}] precision={precision:.4f} recall={recall:.4f} f1={f1:.4f}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
