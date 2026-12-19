import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from anomaly_models import (
    IMAGE_SIZE,
    ClassicalScorer,
    ImagePathDataset,
    anomaly_boxes,
    evaluate_public_test,
    image_score,
    image_tensor,
    calibrate_triage_thresholds,
    load_scorer,
    public_test_samples,
    resize_rgb,
    train_scorer,
)


class ImagePreparationTests(unittest.TestCase):
    def test_resize_keeps_rgb_and_expected_dimensions(self) -> None:
        image = Image.new("RGB", (80, 40), color=(10, 20, 30))
        result = resize_rgb(image)
        self.assertEqual(result.shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))
        self.assertEqual(result.dtype, np.uint8)
        tensor = image_tensor(image)
        self.assertEqual(tuple(tensor.shape), (3, IMAGE_SIZE[1], IMAGE_SIZE[0]))

    def test_image_dataset_reuses_preprocessed_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "normal.png"
            Image.new("RGB", (8, 8), color=(255, 128, 0)).save(path)
            dataset = ImagePathDataset([path])
            path.unlink()
            tensor = dataset[0]
        self.assertEqual(tuple(tensor.shape), (3, IMAGE_SIZE[1], IMAGE_SIZE[0]))
        self.assertAlmostEqual(float(tensor[0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(tensor[1, 0, 0]), 128 / 255)
        self.assertEqual(float(tensor[2, 0, 0]), 0.0)

    def test_classical_scorer_highlights_a_local_change(self) -> None:
        feature_mean = np.zeros((3, IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.float32)
        feature_std = np.ones_like(feature_mean)
        histogram = np.ones(64, dtype=np.float64)
        scorer = ClassicalScorer(feature_mean, feature_std, histogram)
        image = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
        image[80:120, 200:240] = 255
        score_map = scorer.predict_map(image)
        self.assertGreater(float(score_map[100, 220]), float(score_map[20, 20]))
        self.assertEqual(scorer.segmentation_mask(score_map).shape, (IMAGE_SIZE[1], IMAGE_SIZE[0]))

    def test_image_score_preserves_small_high_scoring_defects(self) -> None:
        score_map = np.zeros((100, 100), dtype=np.float32)
        score_map[0, 0] = 100
        self.assertEqual(image_score(score_map), 10)

    def test_image_score_reduces_sensitivity_to_an_isolated_hot_pixel(self) -> None:
        score_map = np.zeros((100, 100), dtype=np.float32)
        score_map[0, 0] = 100
        score_map[10:20, 10:20] = 5
        self.assertEqual(image_score(score_map), 14.5)
        self.assertLess(image_score(score_map), float(score_map.max()))

    def test_classical_model_round_trips_with_pt_extension(self) -> None:
        feature_mean = np.full((3, IMAGE_SIZE[1], IMAGE_SIZE[0]), 12, dtype=np.float32)
        feature_std = np.full_like(feature_mean, 2)
        histogram = np.arange(64, dtype=np.float64)
        scorer = ClassicalScorer(feature_mean, feature_std, histogram)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "classical.pt"
            scorer.save(path)
            restored = ClassicalScorer.load(path)
        np.testing.assert_array_equal(restored.feature_mean, feature_mean)
        np.testing.assert_array_equal(restored.feature_std, feature_std)
        np.testing.assert_array_equal(restored.histogram, histogram)

    def test_autoencoder_trains_saves_and_scores(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_folder = root / "train" / "good"
            train_folder.mkdir(parents=True)
            for index in range(4):
                Image.new("RGB", (32, 32), color=(index * 20, 40, 80)).save(train_folder / f"{index}.png")
            second_root = root / "second_category"
            second_train_folder = second_root / "train" / "good"
            second_train_folder.mkdir(parents=True)
            Image.new("RGB", (32, 32), color=(10, 20, 30)).save(second_train_folder / "normal.png")
            artifact = root / "artifacts" / "autoencoder.pt"
            train_scorer("autoencoder", [root, second_root], artifact, epochs=1)
            scorer = load_scorer("autoencoder", artifact)
            score_map = scorer.predict_map(Image.new("RGB", (32, 32), color=(20, 40, 80)))
        self.assertEqual(score_map.shape, (IMAGE_SIZE[1], IMAGE_SIZE[0]))
        self.assertTrue(np.isfinite(score_map).all())

    def test_evaluation_reports_global_and_per_category_metrics(self) -> None:
        class PixelScorer:
            def predict_map(self, image: Image.Image | np.ndarray) -> np.ndarray:
                value = 1.0 if np.asarray(image)[0, 0, 0] else 0.0
                return np.full((IMAGE_SIZE[1], IMAGE_SIZE[0]), value, dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            roots = {}
            for category in ("can", "fabric"):
                root = Path(temporary_directory) / category
                for folder in ("test_public/good", "test_public/bad", "test_public/ground_truth/bad"):
                    (root / folder).mkdir(parents=True)
                Image.new("RGB", (8, 8), color="black").save(root / "test_public/good/normal.png")
                Image.new("RGB", (8, 8), color="white").save(root / "test_public/bad/defect.png")
                Image.new("L", (8, 8), color=255).save(root / "test_public/ground_truth/bad/defect_mask.png")
                roots[category] = root
            result = evaluate_public_test(
                PixelScorer(),
                roots,
                {"image": 0.5, "pixel": 0.5},
            )
            category_threshold_result = evaluate_public_test(
                PixelScorer(),
                roots,
                {
                    "can": {
                        "image": 1.1,
                        "review": 0.5,
                        "anomaly": 1.1,
                        "pixel": 0.5,
                    },
                    "fabric": {
                        "image": 0.5,
                        "review": 0.2,
                        "anomaly": 0.5,
                        "pixel": 0.5,
                    },
                },
            )
        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["image_auroc"], 1.0)
        self.assertEqual(set(result["per_category"]), {"can", "fabric"})
        self.assertEqual(result["per_category"]["can"]["recall"], 1.0)
        self.assertEqual(category_threshold_result["per_category"]["can"]["recall"], 0.0)
        self.assertEqual(category_threshold_result["per_category"]["fabric"]["recall"], 1.0)
        self.assertEqual(
            category_threshold_result["per_category"]["can"]["decision_counts"],
            {"saine": 1, "a_verifier": 1, "anomalie": 0},
        )
        self.assertEqual(
            category_threshold_result["per_category"]["fabric"]["decision_counts"],
            {"saine": 1, "a_verifier": 0, "anomalie": 1},
        )

    def test_triage_thresholds_are_ordered_validation_quantiles(self) -> None:
        class ScoreByColor:
            def predict_map(self, image: Image.Image | np.ndarray) -> np.ndarray:
                rgb = resize_rgb(image)
                return np.full(
                    (IMAGE_SIZE[1], IMAGE_SIZE[0]),
                    float(rgb[0, 0, 0]),
                    dtype=np.float32,
                )

        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = []
            for index in range(10):
                path = Path(temporary_directory) / f"{index}.png"
                Image.new("RGB", (4, 4), color=(index * 10, 0, 0)).save(path)
                paths.append(path)
            thresholds = calibrate_triage_thresholds(ScoreByColor(), paths)
        self.assertLess(thresholds["review"], thresholds["anomaly"])
        self.assertIn("pixel", thresholds)

    def test_box_threshold_returns_localized_region(self) -> None:
        score_map = np.zeros((40, 60), dtype=np.float32)
        score_map[10:20, 15:25] = 5
        boxes = anomaly_boxes(score_map, threshold=2)
        self.assertTrue(boxes)
        x, y, width, height = boxes[0]
        self.assertLessEqual(x, 15)
        self.assertLessEqual(y, 10)
        self.assertGreaterEqual(x + width, 25)
        self.assertGreaterEqual(y + height, 20)

    def test_public_test_pairs_bad_images_with_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for folder in ("test_public/good", "test_public/bad", "test_public/ground_truth/bad"):
                (root / folder).mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(root / "test_public/good/normal.png")
            Image.new("RGB", (8, 8)).save(root / "test_public/bad/sample.png")
            Image.new("L", (8, 8)).save(root / "test_public/ground_truth/bad/sample_mask.png")
            samples = public_test_samples(root)
            self.assertEqual(len(samples), 2)
            self.assertEqual(sum(sample.label for sample in samples), 1)
            self.assertTrue(next(sample for sample in samples if sample.label).mask_path.is_file())


if __name__ == "__main__":
    unittest.main()
