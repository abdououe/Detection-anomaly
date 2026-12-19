from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_curve, roc_curve

from anomaly_models import (
    calibrate_thresholds,
    image_score,
    load_scorer,
    normal_image_paths,
    public_test_samples,
)


def artifact_for(category: str, model: str, artifacts_root: Path) -> Path:
    root = artifacts_root / "categories" / category
    candidates = {
        "classical": (root / "classical_pipeline_v2.pt", root / "classical.pt"),
        "autoencoder": (root / "autoencoder_20epochs.pt",),
        "patchcore": (root / "patchcore.pt",),
    }[model]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Artefact absent pour {category}/{model}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/local_error_analysis"))
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    data_root = args.data_root.resolve() if args.data_root.is_absolute() else (base / args.data_root).resolve()
    artifacts_root = args.artifacts_root.resolve() if args.artifacts_root.is_absolute() else (base / args.artifacts_root).resolve()
    output = args.output.resolve() if args.output.is_absolute() else (base / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    report = {"limitations": "Public test used; no independent untouched test.", "categories": {}}
    for category in ("can", "fabric", "sheet_metal"):
        root = data_root / category
        category_report = {}
        for model_name in ("classical", "autoencoder", "patchcore"):
            artifact = artifact_for(category, model_name, artifacts_root)
            scorer = load_scorer(model_name, artifact)
            thresholds = calibrate_thresholds(
                scorer,
                normal_image_paths(root, split="validation"),
            )
            labels, scores, failures = [], [], []
            for sample in public_test_samples(root):
                with Image.open(sample.image_path) as image:
                    score_map = scorer.predict_map(image)
                score = image_score(score_map)
                predicted = int(score >= thresholds["image"])
                labels.append(sample.label)
                scores.append(score)
                if predicted != sample.label:
                    failures.append(
                        {
                            "path": sample.image_path.name,
                            "expected": "anomaly" if sample.label else "good",
                            "predicted": "anomaly" if predicted else "good",
                            "score": score,
                        }
                    )

            labels_array = np.asarray(labels)
            scores_array = np.asarray(scores)
            roc_fpr, roc_tpr, roc_threshold = roc_curve(labels_array, scores_array)
            precision, recall, pr_threshold = precision_recall_curve(labels_array, scores_array)
            curves = {
                "roc_fpr": roc_fpr.tolist(),
                "roc_tpr": roc_tpr.tolist(),
                "roc_threshold": roc_threshold.tolist(),
                "pr_precision": precision.tolist(),
                "pr_recall": recall.tolist(),
                "pr_threshold": pr_threshold.tolist(),
            }
            (output / f"{category}_{model_name}_curves.json").write_text(
                json.dumps(curves, indent=2),
                encoding="utf-8",
            )
            failure_csv = output / f"{category}_{model_name}_failures.csv"
            with failure_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("path", "expected", "predicted", "score"),
                )
                writer.writeheader()
                writer.writerows(failures)
            category_report[model_name] = {
                "threshold": thresholds,
                "failure_count": len(failures),
                "curves": str(output / f"{category}_{model_name}_curves.json"),
                "failures": str(failure_csv),
            }
            print(f"[{category}/{model_name}] failures={len(failures)}", flush=True)
        report["categories"][category] = category_report

    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Report: {output/'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
