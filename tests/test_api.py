import base64
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import api


class FixtureScorer:
    def predict_map(self, _image: Image.Image) -> np.ndarray:
        del _image
        score_map = np.zeros((240, 512), dtype=np.float32)
        score_map[80:100, 160:180] = 5
        return score_map


class PredictionApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_models = api.loaded_models.copy()
        self.previous_dataset_dir = api.DATASET_DIR
        self.previous_shared_dataset_dirs = api.SHARED_DATASET_DIRS.copy()
        self.previous_specialist_dataset_dirs = api.SPECIALIST_DATASET_DIRS.copy()
        self.previous_evaluation_state = api.evaluation_in_progress
        api.loaded_models.clear()
        api.evaluation_in_progress = False
        api.loaded_models[("classical", 0)] = api.LoadedModel(
            scorer=FixtureScorer(),
            thresholds={"image": 4.0, "pixel": 2.0},
            artifact_path=api.BASE_DIR / "fixture",
        )
        self.temporary_directory = tempfile.TemporaryDirectory()
        api.DATASET_DIR = Path(self.temporary_directory.name)
        (api.DATASET_DIR / "test_public" / "good").mkdir(parents=True)
        (api.DATASET_DIR / "test_public" / "bad").mkdir(parents=True)
        self.client = TestClient(api.app)

    def tearDown(self) -> None:
        api.loaded_models.clear()
        api.loaded_models.update(self.previous_models)
        api.DATASET_DIR = self.previous_dataset_dir
        api.SHARED_DATASET_DIRS = self.previous_shared_dataset_dirs
        api.SPECIALIST_DATASET_DIRS = self.previous_specialist_dataset_dirs
        api.evaluation_in_progress = self.previous_evaluation_state
        self.temporary_directory.cleanup()
        self.client.close()

    @staticmethod
    def image_upload() -> bytes:
        buffer = BytesIO()
        Image.new("RGB", (64, 64), color="white").save(buffer, format="PNG")
        return buffer.getvalue()

    def test_prediction_returns_decision_heatmap_and_boxes(self) -> None:
        response = self.client.post(
            "/predict/classical",
            files={"file": ("sample.png", self.image_upload(), "image/png")},
        )
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["decision"], "anomalie")
        self.assertEqual(result["score_method"], "top_0.001_mean")
        self.assertEqual((result["map_width"], result["map_height"]), (512, 240))
        heatmap = base64.b64decode(result["heatmap_png_base64"])
        self.assertTrue(heatmap.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(result["boxes"])

    def test_prediction_rejects_non_image_upload(self) -> None:
        response = self.client.post(
            "/predict/classical",
            files={"file": ("not-image.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)

    def test_baseline_steps_show_preprocessing_without_a_trained_model(self) -> None:
        with patch("api.ARTIFACT_DIR", Path(self.temporary_directory.name)):
            response = self.client.post(
                "/ui/baseline_steps?category=can",
                files={"file": ("sample.png", self.image_upload(), "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        steps = response.json()["steps"]
        self.assertEqual(len(steps), 11)
        self.assertEqual(steps[-1]["title"], "11. Prétraitement (modèle non entraîné)")
        self.assertIn("Aucun modèle classique entraîné", steps[-1]["description"])

    def test_baseline_steps_do_not_hide_model_loading_errors(self) -> None:
        artifact = Path(self.temporary_directory.name) / "categories" / "can" / "classical.pt"
        artifact.parent.mkdir(parents=True)
        artifact.touch()
        with patch("api.ARTIFACT_DIR", Path(self.temporary_directory.name)), patch(
            "api.load_scorer", side_effect=RuntimeError("modèle invalide")
        ):
            with self.assertRaisesRegex(RuntimeError, "modèle invalide"):
                self.client.post(
                    "/ui/baseline_steps?category=can",
                    files={"file": ("sample.png", self.image_upload(), "image/png")},
                )

    def test_shared_model_prediction_requires_a_category(self) -> None:
        api.loaded_models[("shared_patchcore", 0)] = api.LoadedModel(
            scorer=FixtureScorer(),
            thresholds={},
            artifact_path=api.BASE_DIR / "shared_fixture",
            category_thresholds={
                "can": {"image": 4.0, "pixel": 2.0},
                "fabric": {"image": 6.0, "pixel": 2.0},
                "sheet_metal": {"image": 4.0, "pixel": 2.0},
            },
        )
        response = self.client.post(
            "/predict/shared_patchcore",
            files={"file": ("sample.png", self.image_upload(), "image/png")},
        )
        self.assertEqual(response.status_code, 422)

    def test_shared_model_applies_the_selected_category_threshold(self) -> None:
        api.loaded_models[("shared_patchcore", 0)] = api.LoadedModel(
            scorer=FixtureScorer(),
            thresholds={},
            artifact_path=api.BASE_DIR / "shared_fixture",
            category_thresholds={
                "can": {"image": 4.0, "pixel": 2.0},
                "fabric": {"image": 6.0, "pixel": 2.0},
                "sheet_metal": {"image": 4.0, "pixel": 2.0},
            },
        )
        response = self.client.post(
            "/predict/shared_patchcore?category=can",
            files={"file": ("sample.png", self.image_upload(), "image/png")},
        )
        fabric_response = self.client.post(
            "/predict/shared_patchcore?category=fabric",
            files={"file": ("sample.png", self.image_upload(), "image/png")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["is_anomaly"])
        self.assertEqual(response.json()["model"], "shared_patchcore")
        self.assertEqual(response.json()["category"], "can")
        self.assertFalse(fabric_response.json()["is_anomaly"])
        self.assertEqual(fabric_response.json()["threshold"], 6.0)

    def test_category_patchcore_returns_review_for_intermediate_scores(self) -> None:
        os.environ.pop("ANOMALY_SAFETY_VALIDATED", None)
        api.loaded_models[("category_patchcore:can", 0)] = api.LoadedModel(
            scorer=FixtureScorer(),
            thresholds={
                "image": 6.0,
                "review": 4.0,
                "anomaly": 6.0,
                "pixel": 2.0,
            },
            artifact_path=api.BASE_DIR / "category_fixture",
        )
        missing_category = self.client.post(
            "/predict/category_patchcore",
            files={"file": ("sample.png", self.image_upload(), "image/png")},
        )
        response = self.client.post(
            "/predict/category_patchcore?category=can",
            files={"file": ("sample.png", self.image_upload(), "image/png")},
        )
        self.assertEqual(missing_category.status_code, 422)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["decision"], "inspection_obligatoire")
        self.assertTrue(response.json()["is_review"])
        self.assertTrue(response.json()["safety_gate_applied"])
        self.assertEqual(response.json()["validation_status"], "not_validated")
        self.assertFalse(response.json()["is_anomaly"])
        self.assertEqual(response.json()["category"], "can")

    def test_shared_training_uses_good_images_from_all_categories(self) -> None:
        roots = {}
        for category in api.SUPPORTED_CATEGORIES:
            root = Path(self.temporary_directory.name) / category
            for split in ("train", "validation"):
                folder = root / split / "good"
                folder.mkdir(parents=True)
                Image.new("RGB", (8, 8), color="white").save(folder / "normal.png")
            roots[category] = root
        api.SHARED_DATASET_DIRS = roots

        with patch("api.train_scorer", return_value=FixtureScorer()) as train, patch(
            "api.calibrate_triage_thresholds",
            return_value={"review": 0.5, "anomaly": 1.0, "pixel": 1.0},
        ) as calibrate, patch("api._save_thresholds"):
            response = self.client.post("/train", json={"model": "shared_patchcore"})

        self.assertEqual(response.status_code, 202)
        self.assertEqual(train.call_args.args[0], "patchcore")
        self.assertEqual(train.call_args.args[1], list(roots.values()))
        self.assertEqual(calibrate.call_count, len(roots))

    def test_specialist_training_requires_and_uses_category(self) -> None:
        root = Path(self.temporary_directory.name) / "sheet_metal"
        for split in ("train", "validation"):
            folder = root / split / "good"
            folder.mkdir(parents=True)
            Image.new("RGB", (8, 8), color="white").save(folder / "normal.png")
        api.SPECIALIST_DATASET_DIRS = {
            **api.SPECIALIST_DATASET_DIRS,
            "sheet_metal": root,
        }

        with patch("api.train_scorer", return_value=FixtureScorer()) as train, patch(
            "api.calibrate_triage_thresholds",
            return_value={"review": 1.0, "anomaly": 2.0, "pixel": 1.5},
        ), patch("api._save_thresholds"):
            response = self.client.post(
                "/train",
                json={"model": "category_patchcore", "category": "sheet_metal"},
            )

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["category"], "sheet_metal")
        self.assertEqual(train.call_args.args[0], "patchcore")
        self.assertEqual(train.call_args.args[1], root)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_deployment_status_endpoint_fails_safe(self) -> None:
        response = self.client.get("/deployment-status")
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["status"], {"NOT_READY_FOR_DEPLOYMENT", "SAFETY_CANDIDATE_READY"})

    def test_comparison_endpoint_tracks_background_job(self) -> None:
        def finish_job(job_id: str, epochs: int) -> None:
            self.assertEqual(epochs, 20)
            api._update_job(job_id, status="completed", progress=1.0, message="Comparaison terminée.")
            api.evaluation_in_progress = False

        with patch("api._run_evaluation", side_effect=finish_job):
            response = self.client.post("/evaluate", json={"epochs": 20})
        self.assertEqual(response.status_code, 202)
        job_id = response.json()["job_id"]
        job_response = self.client.get(f"/jobs/{job_id}")
        self.assertEqual(job_response.status_code, 200)
        self.assertEqual(job_response.json()["status"], "completed")


if __name__ == "__main__":
    unittest.main()
