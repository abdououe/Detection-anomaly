from __future__ import annotations

import csv
import json
from pathlib import Path


def main() -> int:
    base = Path(__file__).resolve().parent
    artifacts = base / "artifacts"
    standard_csv = artifacts / "academic_three_model_comparison.csv"
    sweep_report = artifacts / "threshold_sweep" / "report.json"
    standard_rows = list(csv.DictReader(standard_csv.open(encoding="utf-8")))
    sweep = json.loads(sweep_report.read_text(encoding="utf-8"))

    recall_optimal = {}
    for category, models in sweep["categories"].items():
        recall_optimal[category] = {}
        for model, metrics in models.items():
            recall_optimal[category][model] = metrics["best_test_recall_100"]

    report = {
        "status": "LOCAL_EXPERIMENTAL",
        "version_1_standard": {
            "description": "Seuil recalibré au 95e percentile des scores validation/good.",
            "rows": standard_rows,
        },
        "version_2_recall_optimal": {
            "description": (
                "Seuil de meilleur rappel observé sur le test public; le seuil a été "
                "sélectionné à partir du test public et n'est pas indépendant."
            ),
            "by_category_and_model": recall_optimal,
        },
        "warnings": [
            "Les anomalies publiques ont déjà été vues dans les expériences antérieures.",
            "La version rappel optimal utilise le test pour choisir le seuil.",
            "Les résultats ne constituent pas une validation indépendante.",
            "Rappel 100 % sur un test local ne garantit pas rappel 100 % en production.",
        ],
    }
    json_path = artifacts / "two_comparison_versions.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Deux versions de comparaison",
        "",
        "> Résultats locaux exploratoires, pas une validation indépendante.",
        "",
        "## Version 1 — seuil standard",
        "",
        "Seuil recalibré au 95e percentile des scores `validation/good`.",
        "",
        "| Catégorie | Modèle | AUROC | Précision | Rappel | F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in standard_rows:
        lines.append(
            f"| {row['category']} | {row['model']} | "
            f"{float(row['image_auroc']):.4f} | "
            f"{float(row['precision']):.4f} | "
            f"{float(row['recall']):.4f} | "
            f"{float(row['image_f1']):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Version 2 — rappel optimal",
            "",
            "Meilleur seuil observé dans le balayage atteignant rappel test 100 %, "
            "sélectionné sur le test public.",
            "",
            "| Catégorie | Modèle | seuil | rappel | précision | spécificité | FP | FN | F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for category, models in recall_optimal.items():
        for model, metrics in models.items():
            if metrics is None:
                continue
            lines.append(
                f"| {category} | {model} | {metrics['threshold']:.6f} | "
                f"{metrics['recall']:.4f} | {metrics['precision']:.4f} | "
                f"{metrics['specificity']:.4f} | {metrics['fp']} | {metrics['fn']} | "
                f"{metrics['f1']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Limite",
            "",
            "- La version rappel optimal utilise le test pour choisir le seuil.",
            "- La version standard reste plus conforme comme comparaison académique.",
            "- Les données locales ne prouvent pas le rappel 100 % sur de nouvelles pièces.",
        ]
    )
    markdown_path = base / "DEUX_VERSIONS_COMPARAISON.md"
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json_path)
    print(markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
