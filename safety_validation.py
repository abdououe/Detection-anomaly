from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from PIL import Image

from anomaly_models import image_score, load_scorer


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dossier requis introuvable : {folder}")
    paths = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"Aucune image trouvée dans : {folder}")
    return paths


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        raise ValueError("Le nombre total doit être supérieur à zéro.")
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total
        + z * z / (4 * total * total)
    ) / denominator
    return center - margin


def score_paths(scorer, paths: list[Path]) -> list[float]:
    scores = []
    for path in paths:
        with Image.open(path) as image:
            scores.append(image_score(scorer.predict_map(image)))
    return scores


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(scores_good: list[float], scores_bad: list[float], threshold: float) -> dict[str, float | int]:
    tp = sum(score >= threshold for score in scores_bad)
    fn = len(scores_bad) - tp
    fp = sum(score >= threshold for score in scores_good)
    tn = len(scores_good) - fp
    recall = tp / len(scores_bad) if scores_bad else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    specificity = tn / len(scores_good) if scores_good else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": recall,
        "precision": precision,
        "specificity": specificity,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validation sécurité reproductible pour un modèle PatchCore."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--test-root", required=True, type=Path)
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--independent-confirmed",
        action="store_true",
        help="Confirme que le jeu de test est externe, jamais utilisé et indépendant.",
    )
    args = parser.parse_args()

    if not 0 < args.target_recall < 1:
        raise ValueError("--target-recall doit être compris entre 0 et 1.")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    scorer = load_scorer("patchcore", args.model)
    validation_good = image_files(args.validation_root / "good")
    validation_bad = image_files(args.validation_root / "bad")
    test_good = image_files(args.test_root / "good")
    test_bad = image_files(args.test_root / "bad")

    validation_good_scores = score_paths(scorer, validation_good)
    validation_bad_scores = score_paths(scorer, validation_bad)
    test_good_scores = score_paths(scorer, test_good)
    test_bad_scores = score_paths(scorer, test_bad)

    candidates = sorted(set(validation_good_scores + validation_bad_scores))
    eligible = []
    for threshold in candidates:
        calibration = metrics(validation_good_scores, validation_bad_scores, threshold)
        recall = float(calibration["recall"])
        tp = int(calibration["tp"])
        lower_bound = wilson_lower_bound(tp, len(validation_bad_scores))
        if recall >= args.target_recall and lower_bound >= args.target_recall:
            eligible.append((float(calibration["specificity"]), threshold, lower_bound))

    if eligible:
        _, threshold, calibration_lower_bound = max(
            eligible,
            key=lambda row: (row[0], row[1]),
        )
    else:
        threshold = None
        calibration_lower_bound = None

    test_metrics = (
        metrics(test_good_scores, test_bad_scores, threshold)
        if threshold is not None
        else None
    )
    test_lower_bound = (
        wilson_lower_bound(int(test_metrics["tp"]), len(test_bad_scores))
        if test_metrics is not None
        else None
    )
    ready = bool(
        args.independent_confirmed
        and threshold is not None
        and test_metrics is not None
        and float(test_metrics["recall"]) >= args.target_recall
        and test_lower_bound is not None
        and test_lower_bound >= args.target_recall
    )

    report = {
        "status": "SAFETY_CANDIDATE_READY" if ready else "NOT_READY_FOR_DEPLOYMENT",
        "target_recall": args.target_recall,
        "independent_confirmed": args.independent_confirmed,
        "model": str(args.model.resolve()),
        "model_sha256": sha256(args.model),
        "validation": {
            "root": str(args.validation_root.resolve()),
            "good_count": len(validation_good),
            "bad_count": len(validation_bad),
            "threshold": threshold,
            "lower_bound": calibration_lower_bound,
        },
        "test": {
            "root": str(args.test_root.resolve()),
            "good_count": len(test_good),
            "bad_count": len(test_bad),
            "metrics": test_metrics,
            "recall_lower_bound": test_lower_bound,
        },
        "blockers": [] if ready else [
            "No independently confirmed untouched test set."
            if not args.independent_confirmed else None,
            "No validation threshold reaches target recall with the required lower bound."
            if threshold is None else None,
            "Test recall or test lower bound remains below target."
            if threshold is not None
            and (
                test_metrics is None
                or float(test_metrics["recall"]) < args.target_recall
                or test_lower_bound is None
                or test_lower_bound < args.target_recall
            )
            else None,
        ],
    }
    report["blockers"] = [blocker for blocker in report["blockers"] if blocker]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
