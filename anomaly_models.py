from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeAlias

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50


IMAGE_SIZE = (512, 240)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SCORE_TOP_FRACTION = 0.001
ProgressCallback: TypeAlias = Callable[[float, str], None]


def resize_rgb(image: Image.Image | np.ndarray, size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = ImageOps.exif_transpose(image).convert("RGB")
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)


def image_tensor(image: Image.Image | np.ndarray) -> torch.Tensor:
    rgb = resize_rgb(image)
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255.0)


def normal_image_paths(dataset_root: Path, split: str = "train") -> list[Path]:
    folder = dataset_root / split / "good"
    if not folder.is_dir():
        raise FileNotFoundError(f"Dossier d'images normales introuvable : {folder}")
    paths = sorted(path for path in folder.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not paths:
        raise ValueError(f"Aucune image normale trouvée dans {folder}")
    return paths


@dataclass(frozen=True)
class TestSample:
    image_path: Path
    label: int
    mask_path: Path | None


def public_test_samples(dataset_root: Path) -> list[TestSample]:
    test_root = dataset_root / "test_public"
    good_folder = test_root / "good"
    bad_folder = test_root / "bad"
    mask_folder = test_root / "ground_truth" / "bad"
    if not good_folder.is_dir() or not bad_folder.is_dir():
        raise FileNotFoundError(f"Répertoires test_public/good et test_public/bad requis dans {test_root}")

    samples = [
        TestSample(path, 0, None)
        for path in sorted(good_folder.iterdir())
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    for path in sorted(bad_folder.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        mask_path = mask_folder / f"{path.stem}_mask.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Masque correspondant introuvable pour {path.name} : {mask_path}")
        samples.append(TestSample(path, 1, mask_path))
    if not samples or not any(sample.label for sample in samples) or not any(not sample.label for sample in samples):
        raise ValueError("test_public doit contenir au moins une image good et une image bad.")
    return samples


class ImagePathDataset(Dataset[torch.Tensor]):
    def __init__(
        self,
        paths: list[Path],
        progress: ProgressCallback | None = None,
    ) -> None:
        self.paths = paths
        self.images: list[torch.Tensor] = []
        progress_interval = max(1, len(self.paths) // 10)
        for index, path in enumerate(self.paths):
            with Image.open(path) as image:
                rgb = resize_rgb(image)
            self.images.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1))
            if progress and ((index + 1) % progress_interval == 0 or index + 1 == len(self.paths)):
                progress(
                    (index + 1) / len(self.paths),
                    f"Prétraitement des images : {index + 1}/{len(self.paths)}",
                )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.images[index].float().div_(255.0)


class ConvAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


@dataclass
class ClassicalScorer:
    feature_mean: np.ndarray
    feature_std: np.ndarray
    histogram: np.ndarray

    def predict_map(self, image: Image.Image | np.ndarray) -> np.ndarray:
        import cv2

        features = _classical_features(image)
        floors = np.array([8.0, 12.0, 8.0], dtype=np.float32)[:, None, None]
        deviations = np.clip(
            np.abs(features - self.feature_mean) / (self.feature_std + floors),
            0,
            10,
        )
        score_map = np.average(deviations, axis=0, weights=[0.35, 0.4, 0.25])
        bins = np.clip(features[0].astype(np.uint8) // 4, 0, 63)
        probabilities = self.histogram[bins] / max(float(self.histogram.sum()), 1.0)
        histogram_score = np.clip(-np.log(probabilities + 1e-8) / 8.0, 0, 1.5)
        score_map += 0.15 * histogram_score
        return cv2.GaussianBlur(score_map.astype(np.float32), (3, 3), 0.5)

    def segmentation_mask(self, score_map: np.ndarray) -> np.ndarray:
        import cv2

        normalized = cv2.normalize(score_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def save(self, path: Path) -> None:
        with path.open("wb") as file:
            np.savez_compressed(
                file,
                feature_mean=self.feature_mean,
                feature_std=self.feature_std,
                histogram=self.histogram,
            )

    @classmethod
    def load(cls, path: Path) -> ClassicalScorer:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                feature_mean=data["feature_mean"].astype(np.float32),
                feature_std=data["feature_std"].astype(np.float32),
                histogram=data["histogram"].astype(np.float64),
            )


def _classical_features(image: Image.Image | np.ndarray) -> np.ndarray:
    import cv2

    rgb = resize_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gaussian = cv2.GaussianBlur(enhanced, (5, 5), 0)
    filtered = cv2.medianBlur(gaussian, 3)
    x_gradient = cv2.Sobel(filtered, cv2.CV_32F, 1, 0, ksize=3)
    y_gradient = cv2.Sobel(filtered, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(x_gradient, y_gradient)
    laplacian = np.abs(cv2.Laplacian(filtered, cv2.CV_32F, ksize=3))
    return np.stack((filtered.astype(np.float32), gradient, laplacian), axis=0)


@dataclass
class AutoencoderScorer:
    model: ConvAutoencoder
    device: torch.device = DEVICE

    def predict_map(self, image: Image.Image | np.ndarray) -> np.ndarray:
        self.model.eval()
        inputs = image_tensor(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            reconstruction = self.model(inputs)
            error = (inputs - reconstruction).abs().mean(dim=1, keepdim=True)
            error = F.avg_pool2d(error, kernel_size=5, stride=1, padding=2)
        return error[0, 0].cpu().numpy()

    def save(self, path: Path) -> None:
        torch.save({"state_dict": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> AutoencoderScorer:
        model = ConvAutoencoder().to(DEVICE)
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return cls(model=model)


class ResNetFeatureExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        network = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.conv1 = network.conv1
        self.bn1 = network.bn1
        self.relu = network.relu
        self.maxpool = network.maxpool
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = (inputs - self.mean) / self.std
        features = self.maxpool(self.relu(self.bn1(self.conv1(inputs))))
        features = self.layer1(features)
        features = self.layer2(features)
        features = F.adaptive_avg_pool2d(features, (15, 32))
        batch, channels, height, width = features.shape
        features = features.reshape(batch, 128, channels // 128, height, width).mean(dim=2)
        features = F.normalize(features, p=2, dim=1)
        return features.permute(0, 2, 3, 1).reshape(batch, height * width, 128)


@dataclass
class PatchCoreScorer:
    extractor: ResNetFeatureExtractor
    memory_bank: torch.Tensor
    device: torch.device = DEVICE

    def predict_map(self, image: Image.Image | np.ndarray) -> np.ndarray:
        self.extractor.eval()
        inputs = image_tensor(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            embeddings = self.extractor(inputs)[0]
            distances = torch.cdist(embeddings, self.memory_bank)
            scores = distances.min(dim=1).values.reshape(1, 1, 15, 32)
            scores = F.interpolate(scores, size=(IMAGE_SIZE[1], IMAGE_SIZE[0]), mode="bilinear", align_corners=False)
        return scores[0, 0].cpu().numpy()

    def save(self, path: Path) -> None:
        torch.save({"memory_bank": self.memory_bank.cpu()}, path)

    @classmethod
    def load(cls, path: Path) -> PatchCoreScorer:
        extractor = ResNetFeatureExtractor().to(DEVICE)
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
        return cls(extractor=extractor, memory_bank=checkpoint["memory_bank"], device=DEVICE)


Scorer: TypeAlias = ClassicalScorer | AutoencoderScorer | PatchCoreScorer


def train_scorer(
    kind: str,
    dataset_root: Path | list[Path],
    artifact_path: Path,
    epochs: int = 5,
    progress: ProgressCallback | None = None,
    memory_seed: int = 42,
) -> Scorer:
    roots = [dataset_root] if isinstance(dataset_root, Path) else dataset_root
    if not roots:
        raise ValueError("Au moins un dossier de données est requis pour l'entraînement.")
    paths = [path for root in roots for path in normal_image_paths(root)]
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    if kind == "classical":
        feature_mean = np.zeros((3, IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.float32)
        feature_m2 = np.zeros_like(feature_mean)
        histogram = np.zeros(64, dtype=np.float64)
        for index, path in enumerate(paths):
            with Image.open(path) as image:
                features = _classical_features(image)
            delta = features - feature_mean
            feature_mean += delta / (index + 1)
            feature_m2 += delta * (features - feature_mean)
            histogram += np.bincount(
                np.clip(features[0].astype(np.uint8) // 4, 0, 63).ravel(),
                minlength=64,
            )
            if progress:
                progress((index + 1) / len(paths), f"Référence normale : {index + 1}/{len(paths)}")
        feature_std = np.sqrt(feature_m2 / max(len(paths) - 1, 1))
        scorer = ClassicalScorer(feature_mean, feature_std, histogram)
    elif kind == "autoencoder":
        if epochs < 1:
            raise ValueError("Le nombre d'époques doit être supérieur à zéro.")
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        model = ConvAutoencoder().to(DEVICE)
        def report_cache_progress(fraction: float, message: str) -> None:
            if progress:
                progress(fraction * 0.1, message)

        loader = DataLoader(
            ImagePathDataset(paths, progress=report_cache_progress),
            batch_size=4,
            shuffle=True,
            num_workers=0,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            image_count = 0
            for batch in loader:
                batch = batch.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = F.l1_loss(model(batch), batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch.size(0)
                image_count += batch.size(0)
            mean_loss = total_loss / image_count
            if progress:
                progress(
                    0.1 + 0.9 * (epoch + 1) / epochs,
                    f"Époque {epoch + 1}/{epochs} — erreur L1 : {mean_loss:.4f}",
                )
        model.eval()
        scorer = AutoencoderScorer(model=model)
    elif kind == "patchcore":
        extractor = ResNetFeatureExtractor().to(DEVICE)
        def report_cache_progress(fraction: float, message: str) -> None:
            if progress:
                progress(fraction * 0.1, message)

        loader = DataLoader(
            ImagePathDataset(paths, progress=report_cache_progress),
            batch_size=8,
            shuffle=False,
            num_workers=0,
        )
        embeddings = []
        for index, batch in enumerate(loader):
            with torch.inference_mode():
                embeddings.append(extractor(batch.to(DEVICE)).reshape(-1, 128).cpu())
            if progress:
                progress(
                    0.1 + 0.9 * (index + 1) / len(loader),
                    f"Extraction PatchCore : {min((index + 1) * 8, len(paths))}/{len(paths)}",
                )
        candidates = torch.cat(embeddings, dim=0)
        generator = torch.Generator().manual_seed(memory_seed)
        count = min(2048, candidates.size(0))
        selection = torch.randperm(candidates.size(0), generator=generator)[:count]
        memory_bank = candidates[selection].to(DEVICE)
        scorer = PatchCoreScorer(extractor=extractor, memory_bank=memory_bank)
    else:
        raise ValueError(f"Modèle inconnu : {kind}")

    scorer.save(artifact_path)
    return scorer


def load_scorer(kind: str, artifact_path: Path) -> Scorer:
    if kind == "classical":
        return ClassicalScorer.load(artifact_path)
    if kind == "autoencoder":
        return AutoencoderScorer.load(artifact_path)
    if kind == "patchcore":
        return PatchCoreScorer.load(artifact_path)
    raise ValueError(f"Modèle inconnu : {kind}")


def image_score(score_map: np.ndarray) -> float:
    values = np.asarray(score_map, dtype=np.float32).ravel()
    if values.size == 0:
        raise ValueError("La carte de scores ne peut pas être vide.")
    count = max(1, int(np.ceil(values.size * IMAGE_SCORE_TOP_FRACTION)))
    top_values = np.partition(values, values.size - count)[-count:]
    return float(np.mean(top_values))


def calibrate_thresholds(scorer: Scorer, validation_paths: list[Path]) -> dict[str, float]:
    if not validation_paths:
        raise ValueError("Le dossier validation/good ne contient aucune image.")
    maps = []
    image_scores = []
    for path in validation_paths:
        with Image.open(path) as image:
            score_map = scorer.predict_map(image)
        maps.append(score_map.astype(np.float32, copy=False))
        image_scores.append(image_score(score_map))
    return {
        "image": float(np.quantile(image_scores, 0.95)),
        "pixel": float(np.quantile(np.concatenate([score_map.ravel() for score_map in maps]), 0.999)),
    }


def calibrate_triage_thresholds(
    scorer: Scorer,
    validation_paths: list[Path],
    review_quantile: float = 0.95,
    anomaly_quantile: float = 0.99,
) -> dict[str, float]:
    if not 0 < review_quantile < anomaly_quantile < 1:
        raise ValueError("Les quantiles doivent respecter 0 < vérification < anomalie < 1.")
    if not validation_paths:
        raise ValueError("Le dossier validation/good ne contient aucune image.")

    image_scores = []
    maps = []
    for path in validation_paths:
        with Image.open(path) as image:
            score_map = scorer.predict_map(image)
        image_scores.append(image_score(score_map))
        maps.append(score_map.astype(np.float32, copy=False).ravel())

    scores = np.asarray(image_scores, dtype=np.float64)
    return {
        "review": float(np.quantile(scores, review_quantile)),
        "anomaly": float(np.quantile(scores, anomaly_quantile)),
        "pixel": float(np.quantile(np.concatenate(maps), 0.999)),
    }


def anomaly_boxes(
    score_map: np.ndarray,
    threshold: float,
    segmentation_mask: np.ndarray | None = None,
) -> list[tuple[int, int, int, int]]:
    import cv2

    if segmentation_mask is None:
        mask = (score_map >= threshold).astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    else:
        mask = (segmentation_mask > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        if area >= 12:
            boxes.append((x, y, width, height))
    return sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)[:5]


def evaluate_public_test(
    scorer: Scorer,
    dataset_root: Path | Mapping[str, Path],
    thresholds: Mapping[str, float] | Mapping[str, Mapping[str, float]],
    progress: ProgressCallback | None = None,
) -> dict[str, object]:
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    multiple_categories = isinstance(dataset_root, Mapping)
    roots = dataset_root if multiple_categories else {dataset_root.name: dataset_root}
    if not roots:
        raise ValueError("Au moins un dossier de test est requis pour l'évaluation.")
    category_samples = {
        category: public_test_samples(root)
        for category, root in roots.items()
    }
    samples = [
        (category, sample)
        for category, category_data in category_samples.items()
        for sample in category_data
    ]
    global_metrics: dict[str, list] = {
        "labels": [],
        "scores": [],
        "predictions": [],
        "review_predictions": [],
        "review_decisions": [],
        "pixel_labels": [],
        "pixel_scores": [],
    }
    metrics_by_category = {
        category: {key: [] for key in global_metrics}
        for category in category_samples
    }
    failures = []
    rng = np.random.default_rng(42)

    for index, (category, sample) in enumerate(samples):
        with Image.open(sample.image_path) as image:
            rgb = resize_rgb(image)
            score_map = scorer.predict_map(rgb)
        score = image_score(score_map)
        sample_thresholds = thresholds if "image" in thresholds else thresholds[category]
        anomaly_threshold = float(sample_thresholds.get("anomaly", sample_thresholds.get("image", 0)))
        review_threshold = sample_thresholds.get("review")
        image_threshold = anomaly_threshold
        prediction = int(score >= image_threshold)
        states = (global_metrics, metrics_by_category[category])
        for state in states:
            state["labels"].append(sample.label)
            state["scores"].append(score)
            state["predictions"].append(prediction)
            if review_threshold is not None:
                state["review_predictions"].append(int(score >= float(review_threshold)))
                if score >= anomaly_threshold:
                    state["review_decisions"].append("anomalie")
                elif score >= float(review_threshold):
                    state["review_decisions"].append("a_verifier")
                else:
                    state["review_decisions"].append("saine")

        if sample.mask_path is not None:
            with Image.open(sample.mask_path) as mask_image:
                mask = np.asarray(
                    mask_image.convert("L").resize(IMAGE_SIZE, Image.Resampling.NEAREST),
                    dtype=np.uint8,
                ) > 0
            positive = np.flatnonzero(mask)
            negative = np.flatnonzero(~mask)
            for indices, target in ((positive, 1), (negative, 0)):
                if indices.size:
                    selected = rng.choice(indices, size=min(5000, indices.size), replace=False)
                    for state in states:
                        state["pixel_labels"].extend([target] * selected.size)
                        state["pixel_scores"].extend(score_map.ravel()[selected].tolist())
        else:
            flat = score_map.ravel()
            selected = rng.choice(flat.size, size=min(5000, flat.size), replace=False)
            for state in states:
                state["pixel_labels"].extend([0] * selected.size)
                state["pixel_scores"].extend(flat[selected].tolist())

        if prediction != sample.label:
            failures.append(
                {
                    "path": sample.image_path,
                    "expected": sample.label,
                    "predicted": prediction,
                    "score": score,
                    "score_map": score_map,
                }
            )
        if progress:
            progress((index + 1) / len(samples), f"Évaluation : {index + 1}/{len(samples)}")

    def summarize(state: dict[str, list]) -> dict[str, object]:
        labels = state["labels"]
        predictions = state["predictions"]
        result: dict[str, object] = {
            "image_auroc": float(roc_auc_score(labels, state["scores"])),
            "image_f1": float(f1_score(labels, predictions, zero_division=0)),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "pixel_auroc_sampled": float(roc_auc_score(state["pixel_labels"], state["pixel_scores"])),
            "false_positives": sum(
                expected == 0 and predicted == 1
                for expected, predicted in zip(labels, predictions)
            ),
            "false_negatives": sum(
                expected == 1 and predicted == 0
                for expected, predicted in zip(labels, predictions)
            ),
            "sample_count": len(labels),
        }
        if state["review_predictions"]:
            review_predictions = state["review_predictions"]
            result["review_threshold_metrics"] = {
                "image_f1": float(f1_score(labels, review_predictions, zero_division=0)),
                "precision": float(precision_score(labels, review_predictions, zero_division=0)),
                "recall": float(recall_score(labels, review_predictions, zero_division=0)),
            }
            result["decision_counts"] = {
                decision: state["review_decisions"].count(decision)
                for decision in ("saine", "a_verifier", "anomalie")
            }
        return result

    result = summarize(global_metrics)
    result["failures"] = failures
    if multiple_categories:
        result["per_category"] = {
            category: summarize(state)
            for category, state in metrics_by_category.items()
        }
    return result
