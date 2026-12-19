from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def align_and_preprocess(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    array = np.asarray(rgb)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(enhanced_rgb).resize(size, Image.Resampling.LANCZOS)


def synthesize_defect(image: Image.Image, seed: int) -> Image.Image:
    rng = random.Random(seed)
    array = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    height, width = array.shape[:2]
    kind = rng.choice(("scratch", "spot", "patch"))
    if kind == "scratch":
        cv2.line(
            array,
            (rng.randrange(width), rng.randrange(height)),
            (rng.randrange(width), rng.randrange(height)),
            (20, 20, 20),
            max(2, min(height, width) // 180),
        )
    elif kind == "spot":
        center = (rng.randrange(width), rng.randrange(height))
        cv2.circle(
            array,
            center,
            max(3, min(height, width) // rng.randint(35, 70)),
            (18, 18, 18),
            -1,
        )
    else:
        x = rng.randrange(max(1, width // 2))
        y = rng.randrange(max(1, height // 2))
        patch_width = max(3, width // rng.randint(12, 25))
        patch_height = max(3, height // rng.randint(12, 25))
        array[y:min(height, y + patch_height), x:min(width, x + patch_width)] = 25
    return Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-count", type=int, default=20)
    args = parser.parse_args()
    input_root = args.input.resolve()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    normal_folder = input_root / "train" / "good"
    paths = [
        path for path in sorted(normal_folder.iterdir())
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ] if normal_folder.is_dir() else []
    if not paths:
        raise FileNotFoundError(normal_folder)

    aligned_root = output_root / "aligned"
    synthetic_root = output_root / "synthetic_validation"
    aligned_root.mkdir(parents=True, exist_ok=True)
    synthetic_root.mkdir(parents=True, exist_ok=True)

    manifest = []
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            aligned = align_and_preprocess(image, (512, 240))
            target = aligned_root / f"{index:05d}_{path.name}"
            aligned.save(target)
            if index < args.synthetic_count:
                synthetic = synthesize_defect(aligned, index + 100)
                synthetic_target = synthetic_root / f"synthetic_{index:05d}.png"
                synthetic.save(synthetic_target)
                manifest.append(("synthetic_validation", str(synthetic_target)))

    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("role", "path"))
        writer.writerows(manifest)

    summary = {
        "input_normal_count": len(paths),
        "aligned_count": len(list(aligned_root.glob("*"))),
        "synthetic_count": len(list(synthetic_root.glob("*"))),
        "aligned_root": str(aligned_root),
        "synthetic_root": str(synthetic_root),
        "manifest": str(manifest_path),
        "warning": "Synthetic defects are for calibration only, never for the final test.",
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
