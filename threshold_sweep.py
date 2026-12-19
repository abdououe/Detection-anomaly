from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from anomaly_models import (
    image_score,
    load_scorer,
    normal_image_paths,
    public_test_samples,
)


def score_paths(scorer, paths: list[Path]) -> list[float]:
    scores = []
    for path in paths:
        with Image.open(path) as image:
            scores.append(image_score(scorer.predict_map(image)))
    return scores


def artifact_for(category: str, model: str, root: Path) -> Path:
    folder = root / "categories" / category
    candidates = {
        "classical": (folder / "classical_pipeline_v2.pt", folder / "classical.pt"),
        "autoencoder": (folder / "autoencoder_20epochs.pt",),
        "patchcore": (folder / "patchcore.pt",),
    }[model]
    return next(path for path in candidates if path.is_file())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/threshold_sweep"))
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    data_root = args.data_root.resolve() if not args.data_root.is_absolute() else args.data_root
    artifacts_root = args.artifacts_root.resolve() if not args.artifacts_root.is_absolute() else args.artifacts_root
    output = args.output.resolve() if not args.output.is_absolute() else args.output
    output.mkdir(parents=True, exist_ok=True)

    report = {"limitations": "Local public test reused.", "categories": {}}
    for category in ("can", "fabric", "sheet_metal"):
        dataset_root = data_root / category
        category_report = {}
        for model_name in ("classical", "autoencoder", "patchcore"):
            artifact = artifact_for(category, model_name, artifacts_root)
            scorer = load_scorer(model_name, artifact)
            samples = public_test_samples(dataset_root)
            good = [sample.image_path for sample in samples if sample.label == 0]
            bad = [sample.image_path for sample in samples if sample.label == 1]
            good_scores = score_paths(scorer, good)
            bad_scores = score_paths(scorer, bad)
            candidates = sorted(set(good_scores + bad_scores))
            rows = []
            for threshold in candidates:
                tp = sum(score >= threshold for score in bad_scores)
                fn = len(bad_scores) - tp
                fp = sum(score >= threshold for score in good_scores)
                tn = len(good_scores) - fp
                recall = tp / len(bad_scores)
                specificity = tn / len(good_scores)
                precision = tp / (tp + fp) if tp + fp else 0.0
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                rows.append(
                    {
                        "threshold": threshold,
                        "tp": tp,
                        "fn": fn,
                        "fp": fp,
                        "tn": tn,
                        "recall": recall,
                        "specificity": specificity,
                        "precision": precision,
                        "f1": f1,
                    }
                )

            csv_path = output / f"{category}_{model_name}_threshold_sweep.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            recall_100 = [row for row in rows if row["recall"] == 1.0]
            best_recall_100 = (
                max(recall_100, key=lambda row: (row["specificity"], row["precision"], row["f1"]))
                if recall_100
                else None
            )
            category_report[model_name] = {
                "threshold_count": len(rows),
                "csv": str(csv_path),
                "best_test_recall_100": best_recall_100,
            }
            print(f"[{category}/{model_name}] thresholds={len(rows)}", flush=True)
        report["categories"][category] = category_report

    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Report: {output/'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
