# Détection d'anomalies industrielles — API FastAPI

API locale pour MVTec AD 2. Elle expose une baseline classique, un autoencodeur convolutionnel, PatchCore par catégorie et un PatchCore partagé. Le modèle `category_patchcore` utilise une mémoire PatchCore et deux seuils calibrés sur les images saines de validation pour la catégorie choisie. Il renvoie `saine`, `a_verifier` ou `anomalie`. L'interface Streamlit a été remplacée par une API REST documentée automatiquement.

## Installation et lancement

Depuis le dossier du projet, avec Python 3.10 ou plus récent :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn api:app --reload
```

La documentation interactive est disponible à [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Par défaut, les détecteurs par catégorie utilisent `data/can/` et `artifacts/` à côté du code. Ils conservent des modèles et seuils distincts, car les apparences normales diffèrent. Pour choisir une autre catégorie, définis son dossier de données et un dossier d'artefacts distinct avant de démarrer une instance :

```powershell
$env:ANOMALY_DATASET_DIR = "C:\Users\abdou\Desktop\DetectionAnomalie\data\fabric"
$env:ANOMALY_ARTIFACT_DIR = "C:\Users\abdou\Desktop\DetectionAnomalie\artifacts\categories\fabric"
python -m uvicorn api:app --reload --port 8001
```

Le `category_patchcore` sélectionne une mémoire dédiée à `can`, `fabric` ou `sheet_metal`, après que l'utilisateur a indiqué la catégorie. Entraîne-le avec `POST /train` et le champ `category`; les poids sont sauvegardés séparément. Pour `sheet_metal`, les données expérimentales sont dans `data/experiments/sheet_metal_70_15_15_dev` : séparation reproductible 70/15/15 des 156 images saines de développement (109/23/24). Les 24 images saines du test officiel sont conservées dans le test et les 90 images défectueuses ne sont pas utilisées pour l'entraînement. Le PatchCore partagé reste disponible pour comparaison, mais utilise une mémoire commune.

Pour exécuter les tests automatisés :

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Le dataset doit contenir `train/good`, `validation/good`, `test_public/good`, `test_public/bad` et `test_public/ground_truth/bad`. Les jeux de test privés ne sont pas utilisés pour l'entraînement ou le choix de seuils.

Les données ne sont pas incluses dans Git. Pour les obtenir à nouveau et installer l'archive localement, consulte [DONNEES.md](DONNEES.md).

## Parcours API

1. `GET /health` vérifie que le service répond; `GET /models` liste les modèles et les artefacts détectés.
2. `POST /train` démarre un entraînement en arrière-plan sur `train/good`, puis calibre les seuils sur `validation/good`. Pour entraîner un spécialiste sheet metal, envoie `{"model":"category_patchcore","category":"sheet_metal"}`. Les seuils de triage sont les quantiles 95 % (`a_verifier`) et 99 % (`anomalie`) des scores de validation sains. `epochs` ne concerne que l'autoencodeur.
3. `GET /jobs/{job_id}` suit l'état, le progrès ou l'erreur du job.
4. `GET /deployment-status` expose le statut de déploiement stocké dans `artifacts/deployment_validation_status.json`.
5. `POST /evaluate` lance une comparaison différée des modèles par catégorie et, si entraîné, du modèle partagé sur les trois `test_public`; interrogez son `job_id` avec `GET /jobs/{job_id}`. Pour le modèle partagé, les résultats donnent aussi les métriques par catégorie avec les seuils correspondants.
6. `POST /predict/{model_name}` accepte un fichier image `multipart/form-data` nommé `file`. Pour `category_patchcore`, précise la catégorie afin d'utiliser le détecteur spécialiste correspondant :

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict/category_patchcore?category=sheet_metal" -F "file=@C:\chemin\vers\image.png"
```

7. `GET /ui` ouvre une interface web locale permettant de tester les modèles `classical`, `autoencoder` ou `patchcore`, une catégorie et les deux versions de seuil :

   - `standard` : seuil recalibré au 95e percentile sur `validation/good`;
   - `recall_optimal` : seuil issu du balayage local rappel test 100 %, sélectionné sur le test public.

La version `recall_optimal` est exploratoire et n'est pas indépendante; elle ne doit pas être présentée comme validée pour la production.

### Validation externe de sécurité

La commande suivante n'est valide que si `validation/bad` et `test/bad` proviennent d'un jeu indépendant confirmé et si le test n'a jamais servi à régler le modèle ou le seuil :

```powershell
python safety_validation.py --model "C:\chemin\vers\patchcore.pt" --validation-root "C:\donnees\validation" --test-root "C:\donnees\test" --target-recall 0.95 --output "artifacts/external_safety_validation.json" --independent-confirmed
```

Le script recherche un seuil dont la borne basse de rappel dépasse la cible sur validation, puis vérifie le test. Il crée `NOT_READY_FOR_DEPLOYMENT` tant qu'aucune preuve indépendante suffisante n'est disponible.

La réponse contient une décision (`saine`, `a_verifier` ou `anomalie`), le score, les deux seuils, une carte de chaleur PNG encodée en base64 et des boîtes candidates exprimées dans le repère redimensionné (512 × 240). Pour afficher l'image de chaleur, décoder `heatmap_png_base64`.

### Porte de sécurité

Les modèles spécialistes ne peuvent pas être présentés comme sûrs sans validation externe indépendante. Par défaut, `/predict/category_patchcore` renvoie `inspection_obligatoire` pour toute pièce et ajoute `validation_status="not_validated"`. L'activation explicite `ANOMALY_SAFETY_VALIDATED=true` doit être réservée à une instance dont la validation est documentée avec rappel ≥95 % et borne basse acceptable. Cette variable ne doit pas être utilisée comme preuve automatique : elle ne remplace ni les données indépendantes ni la revue qualité.

## Corrections de conception

- Le score image est maintenant la moyenne des **0,1 % de pixels aux scores les plus élevés**, au lieu du maximum d'un pixel. Cela réduit l'influence d'un pixel isolé; son effet sur les performances doit être confirmé par une nouvelle évaluation et n'est pas garanti d'améliorer l'AUROC.
- Pour `category_patchcore`, les seuils 95 % et 99 % produisent respectivement `a_verifier` et `anomalie`; ces seuils sont des niveaux de suspicion, pas une probabilité ni une garantie de qualité. Les deux sont calibrés uniquement sur les normales de validation.
- `sheet_metal` expérimental suit 109 normales d'entraînement, 23 de validation et 24 normales de holdout (70/15/15 arrondi); le test inclut aussi les 24 normales et les 90 anomalies du test public officiel. Les anomalies ne sont jamais utilisées pour entraîner le détecteur.
- Le PatchCore partagé apprend les normalités des trois catégories dans une même mémoire; `category_patchcore` utilise plutôt des mémoires spécialisées. Les résultats doivent être contrôlés par catégorie.
- Les mesures des spécialistes et du triage sont enregistrées dans `artifacts/category_specialist_triage_evaluation.json`. Elles restent exploratoires, car les anomalies du test public ont déjà été consultées dans les essais antérieurs.
- Les expérimentations de seuil à rappel élevé sont conservées dans `artifacts/sheet_metal_safety_threshold_experiment.json`; elles ne constituent pas une validation indépendante et le service reste bloqué en inspection obligatoire par défaut.
- Les seuils préexistants utilisant l'ancien score maximum sont recalculés avant l'inférence.
- Les uploads sont limités à 10 Mo et les images sont contrôlées avant inférence. L'API est destinée au développement local : ne l'expose pas sur un réseau public sans authentification et configuration de sécurité.

## Modèles et limites

La baseline classique suit niveaux de gris → CLAHE → filtres Gaussian/Median → Sobel/Laplacien/histogramme → Otsu → ouverture/fermeture morphologique. PatchCore utilise des caractéristiques intermédiaires ResNet-50 et une mémoire aléatoire limitée à 2 048 patches; c'est une simplification pédagogique. La validation et le test publics sont petits; les métriques sont exploratoires et le test ne doit pas servir à régler le seuil.
