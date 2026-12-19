from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from anomaly_models import (
    calibrate_thresholds,
    evaluate_public_test,
    normal_image_paths,
    train_scorer,
)


CATEGORIES = ("can", "fabric", "sheet_metal")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/patchcore_robustness.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    data_root = args.data_root.resolve() if args.data_root.is_absolute() else (base / args.data_root).resolve()
    output = args.output.resolve() if args.output.is_absolute() else (base / args.output).resolve()
    torch.set_num_threads(min(4, torch.get_num_threads()))

    report = {"model": "patchcore", "seeds": args.seeds, "categories": {}}
    for category in CATEGORIES:
        dataset_root = data_root / category
        rows = []
        for seed in args.seeds:
            started = time.perf_counter()
            with __import__("tempfile").TemporaryDirectory(prefix=f"{category}_{seed}_") as temporary:
                artifact = Path(temporary) / "patchcore.pt"
                scorer = train_scorer(
                    "patchcore",
                    dataset_root,
                    artifact,
                    memory_seed=seed,
                )
                thresholds = calibrate_thresholds(
                    scorer,
                    normal_image_paths(dataset_root, split="validation"),
                )
                result = evaluate_public_test(scorer, dataset_root, thresholds)
            rows.append(
                {
                    "seed": seed,
                    "elapsed_seconds": round(time.perf_counter() - started, 2),
                    "image_auroc": result["image_auroc"],
                    "precision": result["precision"],
                    "recall": result["recall"],
                    "image_f1": result["image_f1"],
                    "false_positives": result["false_positives"],
                    "false_negatives": result["false_negatives"],
                }
            )
            print(f"[{category}/seed={seed}] {json.dumps(rows[-1], ensure_ascii=False)}", flush=True)

        metrics = ("image_auroc", "precision", "recall", "image_f1")
        report["categories"][category] = {
            "runs": rows,
            "mean": {metric: float(np.mean([row[metric] for row in rows])) for metric in metrics},
            "std_population": {metric: float(np.std([row[metric] for row in rows], ddof=0)) for metric in metrics},
        }

    report["limitations"] = (
        "Local public test reused; seeds change PatchCore memory sampling only; "
        "no independent test or multi-split resampling."
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
