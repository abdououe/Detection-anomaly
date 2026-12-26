from __future__ import annotations

import base64
import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from anomaly_models import (
    IMAGE_SCORE_TOP_FRACTION,
    IMAGE_SIZE,
    ClassicalScorer,
    Scorer,
    anomaly_boxes,
    calibrate_thresholds,
    calibrate_triage_thresholds,
    evaluate_public_test,
    image_score,
    load_scorer,
    normal_image_paths,
    resize_rgb,
    train_scorer,
)


logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
_configured_dataset = os.environ.get("ANOMALY_DATASET_DIR")
if _configured_dataset:
    DATASET_DIR = Path(_configured_dataset).expanduser()
else:
    _dataset_candidates = (BASE_DIR / "data" / "can", BASE_DIR / "can")
    DATASET_DIR = next(
        (path for path in _dataset_candidates if (path / "train" / "good").is_dir()),
        _dataset_candidates[0],
    )
ARTIFACT_DIR = Path(os.environ.get("ANOMALY_ARTIFACT_DIR", str(BASE_DIR / "artifacts"))).expanduser()
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
SCORE_METHOD = f"top_{IMAGE_SCORE_TOP_FRACTION:g}_mean"
SHARED_MODEL_NAME = "shared_patchcore"
SPECIALIST_MODEL_NAME = "category_patchcore"
ModelName = Literal[
    "classical",
    "autoencoder",
    "patchcore",
    "shared_patchcore",
    "category_patchcore",
]
SUPPORTED_CATEGORIES = ("can", "fabric", "sheet_metal")

if all((BASE_DIR / "data" / category / "train" / "good").is_dir() for category in SUPPORTED_CATEGORIES):
    _shared_dataset_base = BASE_DIR / "data"
elif DATASET_DIR.name in SUPPORTED_CATEGORIES:
    _shared_dataset_base = DATASET_DIR.parent
else:
    _shared_dataset_base = DATASET_DIR
SHARED_DATASET_DIRS = {
    category: _shared_dataset_base / category
    for category in SUPPORTED_CATEGORIES
}
SPECIALIST_DATASET_DIRS = dict(SHARED_DATASET_DIRS)
_sheet_metal_experiment = (
    BASE_DIR / "data" / "experiments" / "sheet_metal_70_15_15_dev"
)
if (_sheet_metal_experiment / "train" / "good").is_dir():
    SPECIALIST_DATASET_DIRS["sheet_metal"] = _sheet_metal_experiment

MODEL_DESCRIPTIONS = {
    "classical": "CLAHE, filtres, contours, histogramme et seuillage d'Otsu.",
    "autoencoder": "Erreur de reconstruction d'un autoencodeur convolutionnel.",
    "patchcore": "Distance aux patches normaux avec caractéristiques ResNet-50.",
}

app = FastAPI(
    title="Détection d'anomalies industrielles",
    description=(
        "API de détection d'anomalies industrielles avec des détecteurs par catégorie, "
        "un PatchCore partagé et des décisions de triage."
    ),
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/ui", status_code=307)


@app.get("/ui", response_class=HTMLResponse)
def comparison_ui() -> HTMLResponse:
    return HTMLResponse(
        """<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Détection d'anomalies - comparaison</title>
  <style>
    body{font-family:Arial,sans-serif;margin:0;background:#f4f6f8;color:#172033}
    main{max-width:1100px;margin:auto;padding:24px}
    .card{background:white;border-radius:12px;padding:20px;margin-bottom:18px;box-shadow:0 2px 12px #0001}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
    label{display:block;font-weight:bold;margin-bottom:6px}
    select,input,button{width:100%;padding:10px;box-sizing:border-box}
    button{background:#155eef;color:white;border:0;border-radius:8px;font-weight:bold;cursor:pointer}
    button:disabled{background:#98a2b3}
    .warning{background:#fff4ce;border-left:5px solid #f79009;padding:12px}
    #results{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
    .model-card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:12px;min-width:0}
    .model-card img{width:100%;border-radius:8px}
    #baseline-steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-top:14px}
    .step-card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:10px}
    .step-card img{width:100%;border-radius:8px}
    @media(max-width:900px){#results{grid-template-columns:1fr}}
  </style>
</head>
<body>
<main>
  <h1>Prototype de détection d'anomalies</h1>
  <div class="card warning">
    <b>Usage expérimental.</b> La version rappel optimal choisit le seuil à partir du test public dans les expériences locales.
    Elle ne doit pas être présentée comme indépendante ou validée pour la production.
  </div>
  <form id="form" class="card">
    <div class="grid">
      <div><label for="category">Catégorie</label><select id="category" name="category"><option>can</option><option>fabric</option><option>sheet_metal</option></select></div>
      <div><label for="version">Version de seuil</label><select id="version" name="version"><option value="standard">Standard - validation/good 95%</option><option value="recall_optimal">Rappel optimal - seuil test exploratoire</option></select></div>
      <div><label for="file">Image</label><input id="file" name="file" type="file" accept="image/*" required></div>
      <div><label for="steps">Pédagogie baseline</label><input id="steps" name="steps" type="checkbox" checked> Afficher les étapes classiques</div>
    </div>
    <br><button id="submit" type="submit">Analyser</button>
  </form>
  <div id="message"></div>
  <div id="results-card" class="card" style="display:none">
    <p id="caveat"></p>
    <div id="results">
      <div class="model-card" id="classical-card"><h2>Baseline classique</h2><p class="output"></p><img alt="Carte classique"></div>
      <div class="model-card" id="autoencoder-card"><h2>Autoencodeur</h2><p class="output"></p><img alt="Carte autoencodeur"></div>
      <div class="model-card" id="patchcore-card"><h2>PatchCore</h2><p class="output"></p><img alt="Carte PatchCore"></div>
    </div>
  </div>
  <div id="steps-card" class="card" style="display:none">
    <h2>Étapes de la baseline classique</h2>
    <div id="baseline-steps"></div>
  </div>
</main>
<script>
const form=document.getElementById('form');
form.addEventListener('submit',async event=>{
 event.preventDefault();
 const submit=document.getElementById('submit');
 submit.disabled=true;
 document.getElementById('message').textContent='Analyse en cours...';
 const data=new FormData(form);
 const file=data.get('file');
 const category=data.get('category');
 const version=data.get('version');
 const showSteps=document.getElementById('steps').checked;
 try{
  const outputs=[];
  for(const model of ['classical','autoencoder','patchcore']){
   const modelData=new FormData();
   modelData.append('file',file,file.name);
   const params=new URLSearchParams({category,model,version});
   const response=await fetch('/ui/predict?'+params,{method:'POST',body:modelData});
   const payload=await response.json();
   if(!response.ok) throw new Error(payload.detail||'Erreur API');
   outputs.push(payload);
  }
  document.getElementById('results-card').style.display='block';
  for(const payload of outputs){
   const card=document.getElementById(payload.model+'-card');
   card.querySelector('.output').textContent=`Décision: ${payload.decision} — score ${payload.score.toFixed(4)} — seuil ${payload.threshold.toFixed(4)}`;
   card.querySelector('img').src='data:image/png;base64,'+payload.heatmap_png_base64;
  }
  document.getElementById('caveat').textContent=version==='recall_optimal'
   ? 'Attention: seuil sélectionné sur le test public dans les expériences locales.'
   : 'Seuil standard recalibré sur validation/good.';
  document.getElementById('message').textContent='';
  if(showSteps){
  const stepData=new FormData();
  stepData.append('file',file,file.name);
  const stepParams=new URLSearchParams({category});
  const stepResponse=await fetch('/ui/baseline_steps?'+stepParams,{method:'POST',body:stepData});
  const stepPayload=await stepResponse.json();
  if(!stepResponse.ok) throw new Error(stepPayload.detail||'Erreur étapes baseline');
  const container=document.getElementById('baseline-steps');
  container.innerHTML='';
  for(const step of stepPayload.steps){
   const card=document.createElement('div');
   card.className='step-card';
   card.innerHTML=`<h3>${step.title}</h3><p>${step.description}</p><img alt="${step.title}" src="data:image/png;base64,${step.image_png_base64}">`;
   container.appendChild(card);
  }
  document.getElementById('steps-card').style.display='block';
  }else{
  document.getElementById('steps-card').style.display='none';
  }
 }catch(error){document.getElementById('message').textContent=error.message}
 submit.disabled=false;
});
</script>
</body>
</html>""",
    )


@dataclass
class LoadedModel:
    scorer: Scorer
    thresholds: dict[str, float]
    artifact_path: Path
    category_thresholds: dict[str, dict[str, float]] = field(default_factory=dict)


loaded_models: dict[tuple[str, int], LoadedModel] = {}
jobs: dict[str, dict[str, object]] = {}
state_lock = threading.RLock()
training_models: set[tuple[str, int]] = set()
evaluation_in_progress = False


class TrainRequest(BaseModel):
    model: ModelName
    epochs: int = Field(default=20, ge=1, le=100)
    category: str | None = None


class TrainResponse(BaseModel):
    job_id: str
    status: Literal["queued"]
    model: str
    epochs: int
    category: str | None = None


class EvaluateRequest(BaseModel):
    epochs: int = Field(default=20, ge=1, le=100)


class PredictionBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class PredictionResponse(BaseModel):
    model: str
    category: str | None = None
    decision: Literal["saine", "a_verifier", "anomalie", "inspection_obligatoire"]
    is_anomaly: bool
    is_review: bool
    safety_gate_applied: bool = False
    validation_status: Literal["not_validated", "safety_validated"] = "not_validated"
    score: float
    threshold: float
    review_threshold: float | None = None
    score_method: str
    map_width: int
    map_height: int
    heatmap_png_base64: str
    boxes: list[PredictionBox]


def _cache_key(model: str, epochs: int) -> tuple[str, int]:
    return model, epochs if model == "autoencoder" else 0


def _cache_key_for_category(model: str, epochs: int, category: str | None) -> tuple[str, int]:
    if model == SPECIALIST_MODEL_NAME:
        if category is None:
            raise ValueError(f"{SPECIALIST_MODEL_NAME} nécessite une catégorie.")
        return f"{model}:{category}", 0
    return _cache_key(model, epochs)


def _artifact_paths(
    model: str,
    epochs: int,
    category: str | None = None,
) -> tuple[Path, Path]:
    if model == "classical":
        artifact = ARTIFACT_DIR / "classical_pipeline_v2.pt"
    elif model == "autoencoder":
        candidates = [ARTIFACT_DIR / f"autoencoder_{epochs}epochs.pt"]
        if epochs == 20:
            candidates.extend(
                ARTIFACT_DIR.glob("autoencoder_20epochs_run_*/autoencoder_20epochs.pth")
            )
        existing_candidates = [path for path in candidates if path.is_file()]
        artifact = max(existing_candidates, key=lambda path: path.stat().st_mtime) if existing_candidates else candidates[0]
    elif model == SHARED_MODEL_NAME:
        artifact = ARTIFACT_DIR / "shared_patchcore.pt"
    elif model == SPECIALIST_MODEL_NAME:
        if category is None or category not in SUPPORTED_CATEGORIES:
            raise ValueError(f"Catégorie requise parmi : {', '.join(SUPPORTED_CATEGORIES)}.")
        if category == "sheet_metal" and SPECIALIST_DATASET_DIRS[category] == _sheet_metal_experiment:
            artifact = ARTIFACT_DIR / "experiments" / "sheet_metal_70_15_15_dev" / "patchcore.pt"
        else:
            artifact = ARTIFACT_DIR / "categories" / category / "patchcore.pt"
    else:
        artifact = ARTIFACT_DIR / "patchcore.pt"
    thresholds = artifact.with_name(f"{artifact.stem}_thresholds.json")
    return artifact, thresholds


def _save_thresholds(path: Path, thresholds: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    payload = {**thresholds, "score_method": SCORE_METHOD, "normal_quantile": 0.95}
    has_triage_thresholds = "review" in thresholds or any(
        isinstance(value, dict) and "review" in value
        for value in thresholds.values()
    )
    if has_triage_thresholds:
        payload["review_quantile"] = 0.95
        payload["anomaly_quantile"] = 0.99
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def _calibrate_shared_thresholds(scorer: Scorer) -> dict[str, dict[str, float]]:
    results = {}
    for category, root in SHARED_DATASET_DIRS.items():
        thresholds = calibrate_triage_thresholds(
            scorer,
            normal_image_paths(root, split="validation"),
        )
        thresholds["image"] = thresholds["anomaly"]
        results[category] = thresholds
    return results


def _load_model(
    model: str,
    epochs: int,
    category: str | None = None,
) -> LoadedModel:
    key = _cache_key_for_category(model, epochs, category)
    with state_lock:
        cached = loaded_models.get(key)
        if cached is not None:
            return cached

    artifact_path, thresholds_path = _artifact_paths(model, epochs, category)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Modèle non entraîné : {artifact_path}")

    scorer_kind = (
        "patchcore"
        if model in (SHARED_MODEL_NAME, SPECIALIST_MODEL_NAME)
        else model
    )
    scorer = load_scorer(scorer_kind, artifact_path)
    thresholds: dict[str, float] | None = None
    category_thresholds: dict[str, dict[str, float]] = {}
    if thresholds_path.is_file():
        try:
            saved_thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
            if isinstance(saved_thresholds, dict) and saved_thresholds.get("score_method") == SCORE_METHOD:
                if model in (SHARED_MODEL_NAME, SPECIALIST_MODEL_NAME):
                    if model == SPECIALIST_MODEL_NAME:
                        saved_thresholds = {
                            name: float(saved_thresholds[name])
                            for name in ("image", "review", "anomaly", "pixel")
                        }
                        thresholds = saved_thresholds
                    else:
                        saved_categories = saved_thresholds.get("categories")
                        if isinstance(saved_categories, dict):
                            category_thresholds = {
                                current_category: {
                                    name: float(saved_categories[current_category][name])
                                    for name in ("image", "review", "anomaly", "pixel")
                                }
                                for current_category in SHARED_DATASET_DIRS
                            }
                else:
                    thresholds = {
                        "image": float(saved_thresholds["image"]),
                        "pixel": float(saved_thresholds["pixel"]),
                    }
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
            logger.warning("Seuils invalides pour %s; recalibration depuis validation/good.", model)

    if model == SHARED_MODEL_NAME:
        if set(category_thresholds) != set(SHARED_DATASET_DIRS):
            category_thresholds = _calibrate_shared_thresholds(scorer)
            _save_thresholds(thresholds_path, {"categories": category_thresholds})
    elif model == SPECIALIST_MODEL_NAME and thresholds is None:
        if category is None:
            raise ValueError(f"{SPECIALIST_MODEL_NAME} nécessite une catégorie.")
        thresholds = calibrate_triage_thresholds(
            scorer,
            normal_image_paths(SPECIALIST_DATASET_DIRS[category], split="validation"),
        )
        thresholds["image"] = thresholds["anomaly"]
        _save_thresholds(thresholds_path, thresholds)
    elif thresholds is None:
        thresholds = calibrate_thresholds(
            scorer,
            normal_image_paths(DATASET_DIR, split="validation"),
        )
        _save_thresholds(thresholds_path, thresholds)

    loaded = LoadedModel(
        scorer=scorer,
        thresholds=thresholds or {},
        artifact_path=artifact_path,
        category_thresholds=category_thresholds,
    )
    with state_lock:
        loaded_models[key] = loaded
    return loaded


def _decode_upload(content: bytes) -> tuple[Image.Image, tuple[int, int]]:
    try:
        with Image.open(BytesIO(content)) as opened:
            original_size = opened.size
            if original_size[0] <= 0 or original_size[1] <= 0:
                raise HTTPException(status_code=400, detail="Dimensions d'image invalides.")
            if original_size[0] * original_size[1] > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image trop grande après décodage.")
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.load()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="Fichier image illisible ou format non pris en charge.") from error
    return image, original_size


def _predict(
    model_name: str,
    epochs: int,
    image: Image.Image,
    category: str | None = None,
) -> PredictionResponse:
    if model_name in (SHARED_MODEL_NAME, SPECIALIST_MODEL_NAME) and category not in SUPPORTED_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"Pour {model_name}, indique category parmi {', '.join(SUPPORTED_CATEGORIES)}.",
        )
    try:
        loaded = _load_model(model_name, epochs, category)
    except FileNotFoundError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    if model_name == SHARED_MODEL_NAME and category is not None:
        thresholds = loaded.category_thresholds[category]
    else:
        thresholds = loaded.thresholds
    score_map = loaded.scorer.predict_map(image)
    score = image_score(score_map)
    review_threshold = thresholds.get("review")
    threshold = thresholds.get("anomaly", thresholds["image"])
    segmentation = (
        loaded.scorer.segmentation_mask(score_map)
        if isinstance(loaded.scorer, ClassicalScorer)
        else None
    )
    boxes = anomaly_boxes(score_map, thresholds["pixel"], segmentation)
    visualization_scale = max(float(np.quantile(score_map, 0.995)), 1e-8)
    heat = np.clip(score_map / visualization_scale * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    encoded, buffer = cv2.imencode(".png", heatmap)
    if not encoded:
        raise RuntimeError("Impossible d'encoder la carte de chaleur.")

    safety_validated = os.environ.get("ANOMALY_SAFETY_VALIDATED", "").lower() == "true"
    if model_name == SPECIALIST_MODEL_NAME and not safety_validated:
        decision = "inspection_obligatoire"
        validation_status = "not_validated"
        safety_gate_applied = True
    elif review_threshold is None:
        decision = "anomalie" if score >= threshold else "saine"
        validation_status = "safety_validated" if safety_validated else "not_validated"
        safety_gate_applied = False
    elif score >= threshold:
        decision = "anomalie"
        validation_status = "safety_validated" if safety_validated else "not_validated"
        safety_gate_applied = False
    elif score >= review_threshold:
        decision = "a_verifier"
        validation_status = "safety_validated" if safety_validated else "not_validated"
        safety_gate_applied = False
    else:
        decision = "saine"
        validation_status = "safety_validated" if safety_validated else "not_validated"
        safety_gate_applied = False
    is_anomaly = decision == "anomalie"
    is_review = decision in ("a_verifier", "inspection_obligatoire")
    return PredictionResponse(
        model=model_name,
        category=(
            category
            if model_name in (SHARED_MODEL_NAME, SPECIALIST_MODEL_NAME)
            else None
        ),
        decision=decision,
        is_anomaly=is_anomaly,
        is_review=is_review,
        safety_gate_applied=safety_gate_applied,
        validation_status=validation_status,
        score=score,
        threshold=threshold,
        review_threshold=review_threshold,
        score_method=SCORE_METHOD,
        map_width=IMAGE_SIZE[0],
        map_height=IMAGE_SIZE[1],
        heatmap_png_base64=base64.b64encode(buffer.tobytes()).decode("ascii"),
        boxes=[PredictionBox(x=x, y=y, width=width, height=height) for x, y, width, height in boxes],
    )


def _update_job(job_id: str, **updates: object) -> None:
    with state_lock:
        jobs[job_id].update(updates)


def _run_training(
    job_id: str,
    model: str,
    epochs: int,
    category: str | None = None,
) -> None:
    key = _cache_key_for_category(model, epochs, category)
    artifact_path, thresholds_path = _artifact_paths(model, epochs, category)
    _update_job(job_id, status="running", message="Initialisation de l'entraînement.")

    def report(progress: float, message: str) -> None:
        _update_job(job_id, progress=round(progress, 4), message=message)

    try:
        if model == SHARED_MODEL_NAME:
            dataset_roots: Path | list[Path] = list(SHARED_DATASET_DIRS.values())
        elif model == SPECIALIST_MODEL_NAME:
            if category is None:
                raise ValueError(f"{SPECIALIST_MODEL_NAME} nécessite une catégorie.")
            dataset_roots = SPECIALIST_DATASET_DIRS[category]
        else:
            dataset_roots = DATASET_DIR
        scorer_kind = (
            "patchcore"
            if model in (SHARED_MODEL_NAME, SPECIALIST_MODEL_NAME)
            else model
        )
        scorer = train_scorer(
            scorer_kind,
            dataset_roots,
            artifact_path,
            epochs=epochs,
            progress=report,
        )
        if model == SHARED_MODEL_NAME:
            category_thresholds = _calibrate_shared_thresholds(scorer)
            thresholds: dict[str, float] = {}
            _save_thresholds(thresholds_path, {"categories": category_thresholds})
        elif model == SPECIALIST_MODEL_NAME:
            if category is None:
                raise ValueError(f"{SPECIALIST_MODEL_NAME} nécessite une catégorie.")
            thresholds = calibrate_triage_thresholds(
                scorer,
                normal_image_paths(
                    SPECIALIST_DATASET_DIRS[category],
                    split="validation",
                ),
            )
            thresholds["image"] = thresholds["anomaly"]
            category_thresholds = {}
            _save_thresholds(thresholds_path, thresholds)
        else:
            thresholds = calibrate_thresholds(
                scorer,
                normal_image_paths(DATASET_DIR, split="validation"),
            )
            category_thresholds = {}
            _save_thresholds(thresholds_path, thresholds)
        with state_lock:
            loaded_models[key] = LoadedModel(
                scorer,
                thresholds,
                artifact_path,
                category_thresholds,
            )
            jobs[job_id].update(
                status="completed",
                progress=1.0,
                message="Entraînement et calibration terminés.",
                artifact=str(artifact_path),
                thresholds=category_thresholds or thresholds,
            )
    except Exception as error:
        logger.exception("Échec du job d'entraînement %s (%s).", job_id, model)
        _update_job(job_id, status="failed", message=str(error), error_type=type(error).__name__)
    finally:
        with state_lock:
            training_models.discard(key)


def _run_evaluation(job_id: str, epochs: int) -> None:
    global evaluation_in_progress
    try:
        rows = []
        test_count: int | None = None
        model_names = tuple(MODEL_DESCRIPTIONS)
        shared_artifact, _ = _artifact_paths(SHARED_MODEL_NAME, 0)
        if shared_artifact.is_file():
            model_names += (SHARED_MODEL_NAME,)
        evaluation_items = [(model_name, None) for model_name in model_names]
        specialist_categories = [
            category
            for category in SUPPORTED_CATEGORIES
            if _artifact_paths(SPECIALIST_MODEL_NAME, 0, category)[0].is_file()
        ]
        evaluation_items.extend(
            (SPECIALIST_MODEL_NAME, category)
            for category in specialist_categories
        )
        for index, (model_name, category) in enumerate(evaluation_items):
            _update_job(
                job_id,
                status="running",
                progress=round(index / len(evaluation_items), 4),
                message=(
                    f"Évaluation de {model_name} ({category})."
                    if category is not None
                    else f"Évaluation de {model_name}."
                ),
            )
            model_epochs = epochs if model_name == "autoencoder" else 0
            loaded = _load_model(model_name, model_epochs, category)
            if model_name == SHARED_MODEL_NAME:
                dataset_roots: Path | dict[str, Path] = SHARED_DATASET_DIRS
                evaluation_thresholds = loaded.category_thresholds
            elif model_name == SPECIALIST_MODEL_NAME and category is not None:
                dataset_roots = SPECIALIST_DATASET_DIRS[category]
                evaluation_thresholds = loaded.thresholds
            else:
                dataset_roots = DATASET_DIR
                evaluation_thresholds = loaded.thresholds

            def report(
                progress: float,
                message: str,
                offset: int = index,
            ) -> None:
                _update_job(
                    job_id,
                    progress=round((offset + progress) / len(evaluation_items), 4),
                    message=(
                        f"{model_name} ({category}) — {message}"
                        if category is not None
                        else f"{model_name} — {message}"
                    ),
                )

            result = evaluate_public_test(
                loaded.scorer,
                dataset_roots,
                evaluation_thresholds,
                progress=report,
            )
            test_count = int(result["sample_count"])
            row = {
                "model": model_name,
                "category": category,
                "epochs": epochs if model_name == "autoencoder" else None,
                "image_auroc": result["image_auroc"],
                "image_f1": result["image_f1"],
                "precision": result["precision"],
                "recall": result["recall"],
                "pixel_auroc_sampled": result["pixel_auroc_sampled"],
                "false_positives": result["false_positives"],
                "false_negatives": result["false_negatives"],
            }
            if "decision_counts" in result:
                row["decision_counts"] = result["decision_counts"]
                row["review_threshold_metrics"] = result["review_threshold_metrics"]
            rows.append(row)
            if "per_category" in result:
                rows[-1]["per_category"] = result["per_category"]
        _update_job(
            job_id,
            status="completed",
            progress=1.0,
            message="Comparaison terminée.",
            dataset={
                "default": str(DATASET_DIR),
                "shared": {name: str(root) for name, root in SHARED_DATASET_DIRS.items()},
                "specialists": {
                    name: str(SPECIALIST_DATASET_DIRS[name])
                    for name in specialist_categories
                },
            },
            sample_count=test_count,
            score_method=SCORE_METHOD,
            threshold_protocol=(
                "Seuils calibrés sur validation/good; category_patchcore utilise q95 "
                "pour à vérifier et q99 pour anomalie"
            ),
            metrics=rows,
        )
    except Exception as error:
        logger.exception("Échec du job d'évaluation %s.", job_id)
        _update_job(job_id, status="failed", message=str(error), error_type=type(error).__name__)
    finally:
        with state_lock:
            evaluation_in_progress = False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/deployment-status")
def deployment_status() -> dict[str, object]:
    status_path = ARTIFACT_DIR / "deployment_validation_status.json"
    if status_path.is_file():
        try:
            return json.loads(status_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.exception("Impossible de lire le statut de déploiement.")
    return {
        "status": "NOT_READY_FOR_DEPLOYMENT",
        "independent_untouched_test_available": False,
        "blockers": ["Statut de validation indisponible ou illisible."],
    }


@app.get("/models")
def list_models() -> list[dict[str, object]]:
    result = []
    for model, description in MODEL_DESCRIPTIONS.items():
        epochs = 20 if model == "autoencoder" else 0
        artifact, _ = _artifact_paths(model, epochs)
        result.append(
            {
                "name": model,
                "description": description,
                "trained": artifact.is_file(),
                "artifact": str(artifact) if artifact.is_file() else None,
                "epochs": epochs or None,
            }
        )
    shared_artifact, _ = _artifact_paths(SHARED_MODEL_NAME, 0)
    result.append(
        {
            "name": SHARED_MODEL_NAME,
            "description": "PatchCore unique entraîné sur les images normales des trois catégories.",
            "trained": shared_artifact.is_file(),
            "artifact": str(shared_artifact) if shared_artifact.is_file() else None,
            "epochs": None,
            "categories": list(SHARED_DATASET_DIRS),
        }
    )
    result.append(
        {
            "name": SPECIALIST_MODEL_NAME,
            "description": "PatchCore par catégorie avec décisions saine, à vérifier ou anomalie.",
            "categories": {
                category: {
                    "trained": _artifact_paths(
                        SPECIALIST_MODEL_NAME,
                        0,
                        category,
                    )[0].is_file(),
                    "artifact": str(
                        _artifact_paths(SPECIALIST_MODEL_NAME, 0, category)[0]
                    ),
                    "dataset": str(SPECIALIST_DATASET_DIRS[category]),
                }
                for category in SUPPORTED_CATEGORIES
            },
        }
    )
    return result


@app.post("/train", response_model=TrainResponse, status_code=202)
def start_training(request: TrainRequest, background_tasks: BackgroundTasks) -> TrainResponse:
    global evaluation_in_progress
    if request.model == SPECIALIST_MODEL_NAME and request.category not in SUPPORTED_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"Pour {SPECIALIST_MODEL_NAME}, indique category parmi {', '.join(SUPPORTED_CATEGORIES)}.",
        )
    if request.model != SPECIALIST_MODEL_NAME and request.category is not None:
        raise HTTPException(
            status_code=422,
            detail="Le paramètre category est réservé au modèle category_patchcore.",
        )
    key = _cache_key_for_category(request.model, request.epochs, request.category)
    if request.model == SHARED_MODEL_NAME:
        dataset_roots = SHARED_DATASET_DIRS.values()
    elif request.model == SPECIALIST_MODEL_NAME and request.category is not None:
        dataset_roots = (SPECIALIST_DATASET_DIRS[request.category],)
    else:
        dataset_roots = (DATASET_DIR,)
    for root in dataset_roots:
        for split in ("train", "validation"):
            good_folder = root / split / "good"
            if not good_folder.is_dir():
                raise HTTPException(
                    status_code=400,
                    detail=f"Dataset {split}/good absent pour {root.name} : {good_folder}",
                )

    with state_lock:
        if evaluation_in_progress:
            raise HTTPException(status_code=409, detail="Une comparaison est en cours.")
        if key in training_models:
            raise HTTPException(status_code=409, detail="Un entraînement de cette configuration est déjà en cours.")
        training_models.add(key)
        job_id = str(uuid.uuid4())
        jobs[job_id] = {
            "job_id": job_id,
            "model": request.model,
            "category": request.category,
            "epochs": request.epochs if request.model == "autoencoder" else None,
            "status": "queued",
            "progress": 0.0,
            "message": "En attente de démarrage.",
        }
    background_tasks.add_task(
        _run_training,
        job_id,
        request.model,
        request.epochs,
        request.category,
    )
    return TrainResponse(
        job_id=job_id,
        status="queued",
        model=request.model,
        epochs=request.epochs if request.model == "autoencoder" else 0,
        category=request.category,
    )


@app.get("/jobs/{job_id}")
def get_training_job(job_id: str) -> dict[str, object]:
    with state_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job introuvable dans ce processus API.")
        return dict(job)


@app.post("/evaluate", status_code=202)
def start_evaluation(
    request: EvaluateRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, str]:
    global evaluation_in_progress
    if not (DATASET_DIR / "test_public" / "good").is_dir() or not (DATASET_DIR / "test_public" / "bad").is_dir():
        raise HTTPException(status_code=400, detail=f"Jeu test_public incomplet dans {DATASET_DIR}.")
    shared_artifact, _ = _artifact_paths(SHARED_MODEL_NAME, 0)
    if shared_artifact.is_file():
        for category, root in SHARED_DATASET_DIRS.items():
            if not (root / "test_public" / "good").is_dir() or not (root / "test_public" / "bad").is_dir():
                raise HTTPException(
                    status_code=400,
                    detail=f"Jeu test_public incomplet pour {category} : {root}",
                )
    for category in SUPPORTED_CATEGORIES:
        specialist_artifact, _ = _artifact_paths(
            SPECIALIST_MODEL_NAME,
            0,
            category,
        )
        root = SPECIALIST_DATASET_DIRS[category]
        if specialist_artifact.is_file() and (
            not (root / "test_public" / "good").is_dir()
            or not (root / "test_public" / "bad").is_dir()
        ):
            raise HTTPException(
                status_code=400,
                detail=f"Jeu test_public incomplet pour le spécialiste {category} : {root}",
            )
    with state_lock:
        if training_models:
            raise HTTPException(status_code=409, detail="Un entraînement est en cours; relance la comparaison ensuite.")
        if evaluation_in_progress:
            raise HTTPException(status_code=409, detail="Une comparaison est déjà en cours.")
        evaluation_in_progress = True
        job_id = str(uuid.uuid4())
        jobs[job_id] = {
            "job_id": job_id,
            "model": "comparison",
            "epochs": request.epochs,
            "status": "queued",
            "progress": 0.0,
            "message": "Comparaison en attente de démarrage.",
        }
    background_tasks.add_task(_run_evaluation, job_id, request.epochs)
    return {"job_id": job_id, "status": "queued"}


@app.post("/predict/{model_name}", response_model=PredictionResponse)
def predict(
    model_name: ModelName,
    file: UploadFile = File(...),
    epochs: int = Query(default=20, ge=1, le=100),
    category: str | None = Query(default=None),
) -> PredictionResponse:
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Fichier trop volumineux; limite : 10 Mo.")
    if not content:
        raise HTTPException(status_code=400, detail="Fichier image vide.")
    image, _ = _decode_upload(content)
    return _predict(model_name, epochs, image, category)


@app.post("/ui/baseline_steps")
def ui_baseline_steps(
    category: str = Query(...),
    file: UploadFile = File(...),
) -> dict[str, object]:
    if category not in SUPPORTED_CATEGORIES:
        raise HTTPException(status_code=422, detail="Catégorie inconnue.")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Fichier trop volumineux; limite : 10 Mo.")
    if not content:
        raise HTTPException(status_code=400, detail="Fichier image vide.")
    image, _ = _decode_upload(content)
    rgb = resize_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gaussian = cv2.GaussianBlur(clahe, (5, 5), 0)
    median = cv2.medianBlur(gaussian, 3)
    x_gradient = cv2.Sobel(median, cv2.CV_32F, 1, 0, ksize=3)
    y_gradient = cv2.Sobel(median, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(x_gradient, y_gradient)
    laplacian = np.abs(cv2.Laplacian(median, cv2.CV_32F, ksize=3))
    gradient_normalized = cv2.normalize(gradient, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    laplacian_normalized = cv2.normalize(laplacian, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, otsu_mask = cv2.threshold(
        cv2.normalize(median, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    def encode_rgb(array: np.ndarray) -> str:
        encoded, buffer = cv2.imencode(".png", cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
        if not encoded:
            raise RuntimeError("Impossible d'encoder une étape RGB.")
        return base64.b64encode(buffer.tobytes()).decode("ascii")

    def encode_gray(array: np.ndarray) -> str:
        encoded, buffer = cv2.imencode(".png", array)
        if not encoded:
            raise RuntimeError("Impossible d'encoder une étape niveaux de gris.")
        return base64.b64encode(buffer.tobytes()).decode("ascii")

    classical_final: np.ndarray | None = None
    category_artifacts = ARTIFACT_DIR / "categories" / category
    artifacts = (
        category_artifacts / "classical_pipeline_v2.pt",
        category_artifacts / "classical.pt",
    )
    artifact = next((path for path in artifacts if path.is_file()), None)
    if artifact is not None:
        classical_scorer = load_scorer("classical", artifact)
        classical_final = classical_scorer.predict_map(rgb)
    if classical_final is not None:
        heat = cv2.normalize(classical_final.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        final_visual = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        encoded, buffer = cv2.imencode(".png", final_visual)
        if not encoded:
            raise RuntimeError("Impossible d'encoder la carte classique.")
        final_b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
        final_title = "11. Carte finale classique"
        final_description = "Carte d'écart normalisée à la référence classique."
    else:
        final_b64 = encode_gray(cv2.normalize(median, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
        final_title = "11. Prétraitement (modèle non entraîné)"
        final_description = "Aucun modèle classique entraîné pour cette catégorie; image après prétraitement."

    kernel = np.ones((3, 3), dtype=np.uint8)
    opening = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
    return {
        "category": category,
        "steps": [
            {"title": "1. Image RGB", "description": "Image redimensionnée à 512 × 240, trois canaux rouge/vert/bleu.", "image_png_base64": encode_rgb(rgb)},
            {"title": "2. Niveaux de gris", "description": "Fusion de RGB en une intensité par pixel.", "image_png_base64": encode_gray(gray)},
            {"title": "3. CLAHE", "description": "Égalisation locale du contraste sans amplification excessive.", "image_png_base64": encode_gray(clahe)},
            {"title": "4. Gaussian blur", "description": "Lissage pour réduire une partie du bruit doux.", "image_png_base64": encode_gray(gaussian)},
            {"title": "5. Median blur", "description": "Suppression des pixels isolés tout en préservant davantage les contours.", "image_png_base64": encode_gray(median)},
            {"title": "6. Sobel", "description": "Magnitude des transitions horizontales et verticales.", "image_png_base64": encode_gray(gradient_normalized)},
            {"title": "7. Laplacien", "description": "Réponses aux changements rapides autour des pixels.", "image_png_base64": encode_gray(laplacian_normalized)},
            {"title": "8. Otsu", "description": "Seuil automatique séparant deux groupes de niveaux.", "image_png_base64": encode_gray(otsu_mask)},
            {"title": "9. Opening", "description": "Érosion puis dilatation pour supprimer les petits objets isolés.", "image_png_base64": encode_gray(opening)},
            {"title": "10. Closing", "description": "Dilatation puis érosion pour fermer les petits trous.", "image_png_base64": encode_gray(closing)},
            {"title": final_title, "description": final_description, "image_png_base64": final_b64},
        ],
    }


@app.post("/ui/predict")
def ui_predict(
    category: str = Query(...),
    model: Literal["classical", "autoencoder", "patchcore"] = Query(...),
    version: Literal["standard", "recall_optimal"] = Query(...),
    file: UploadFile = File(...),
) -> dict[str, object]:
    if category not in SUPPORTED_CATEGORIES:
        raise HTTPException(status_code=422, detail="Catégorie inconnue.")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Fichier trop volumineux; limite : 10 Mo.")
    if not content:
        raise HTTPException(status_code=400, detail="Fichier image vide.")
    image, _ = _decode_upload(content)

    category_artifacts = ARTIFACT_DIR / "categories" / category
    if model == "classical":
        candidates = (
            category_artifacts / "classical_pipeline_v2.pt",
            category_artifacts / "classical.pt",
        )
    elif model == "autoencoder":
        candidates = (category_artifacts / "autoencoder_20epochs.pt",)
    else:
        candidates = (category_artifacts / "patchcore.pt",)
    artifact = next((path for path in candidates if path.is_file()), None)
    if artifact is None:
        raise HTTPException(
            status_code=409,
            detail=f"Modèle {model}/{category} non entraîné.",
        )

    thresholds_path = artifact.with_name(f"{artifact.stem}_thresholds.json")
    standard_thresholds: dict[str, float] = {}
    if thresholds_path.is_file():
        try:
            saved = json.loads(thresholds_path.read_text(encoding="utf-8"))
            standard_thresholds = {
                "image": float(saved.get("image", saved.get("anomaly"))),
                "pixel": float(saved["pixel"]),
            }
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            standard_thresholds = {}
    if not standard_thresholds:
        dataset_root = BASE_DIR / "data" / category
        standard_thresholds = calibrate_thresholds(
            load_scorer(model, artifact),
            normal_image_paths(dataset_root, split="validation"),
        )

    threshold = standard_thresholds["image"]
    if version == "recall_optimal":
        sweep_path = ARTIFACT_DIR / "threshold_sweep" / "report.json"
        if not sweep_path.is_file():
            raise HTTPException(
                status_code=409,
                detail="Balayage rappel optimal indisponible.",
            )
        sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
        try:
            threshold = float(
                sweep["categories"][category][model]["best_test_recall_100"]["threshold"]
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            raise HTTPException(
                status_code=409,
                detail=f"Seuil rappel optimal indisponible pour {model}/{category}.",
            )

    scorer = load_scorer(model, artifact)
    score_map = scorer.predict_map(image)
    score = image_score(score_map)
    segmentation = (
        scorer.segmentation_mask(score_map)
        if isinstance(scorer, ClassicalScorer)
        else None
    )
    boxes = anomaly_boxes(
        score_map,
        standard_thresholds["pixel"],
        segmentation,
    )
    visualization_scale = max(float(np.quantile(score_map, 0.995)), 1e-8)
    heat = np.clip(score_map / visualization_scale * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    encoded, buffer = cv2.imencode(".png", heatmap)
    if not encoded:
        raise RuntimeError("Impossible d'encoder la carte de chaleur.")

    is_anomaly = score >= threshold
    return {
        "model": model,
        "category": category,
        "version": version,
        "decision": "anomalie" if is_anomaly else "saine",
        "is_anomaly": is_anomaly,
        "score": score,
        "threshold": threshold,
        "heatmap_png_base64": base64.b64encode(buffer.tobytes()).decode("ascii"),
        "boxes": [
            {"x": x, "y": y, "width": width, "height": height}
            for x, y, width, height in boxes
        ],
    }
