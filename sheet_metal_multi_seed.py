from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import torch

from anomaly_models import (
    calibrate_thresholds,
    evaluate_public_test,
    normal_image_paths,
    train_scorer,
)


def main() -> int:
    base = Path(__file__).resolve().parent
    root = base / "data" / "sheet_metal"
    seeds = (42, 43, 44)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = []

    for seed in seeds:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"sheet_metal_seed_{seed}_") as temporary:
            artifact = Path(temporary) / "patchcore.pt"
            scorer = train_scorer(
                "patchcore",
                root,
                artifact,
                memory_seed=seed,
            )
            thresholds = calibrate_thresholds(
                scorer,
                normal_image_paths(root, split="validation"),
            )
            result = evaluate_public_test(scorer, root, thresholds)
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
        print(f"[seed={seed}] {json.dumps(rows[-1], ensure_ascii=False)}", flush=True)

    import numpy as np

    summary = {
        "category": "sheet_metal",
        "model": "patchcore",
        "seed_results": rows,
        "mean": {
            metric: float(np.mean([row[metric] for row in rows]))
            for metric in ("image_auroc", "precision", "recall", "image_f1")
        },
        "std": {
            metric: float(np.std([row[metric] for row in rows], ddof=0))
            for metric in ("image_auroc", "precision", "recall", "image_f1")
        },
        "limitations": "Local public test reused; 3 seeds only.",
    }
    output = base / "artifacts" / "sheet_metal_patchcore_multi_seed.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
