# Télécharger les données MVTec AD 2

## Lien officiel

La page officielle du dataset est :

<https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2>

Le téléchargement nécessite de remplir le formulaire sur cette page. MVTec ne fournit donc pas de lien direct permanent à intégrer au projet. Après avoir téléchargé l'archive depuis le site officiel, place-la dans un dossier temporaire.

## Extraire l'archive sous Windows

Depuis la racine du projet, indique le chemin de l'archive téléchargée et choisis un dossier de destination vide :

```powershell
$archive = (Resolve-Path "C:\chemin\vers\MVTecAD2.zip").Path
$destination = Join-Path (Get-Location) "data\mvtec_ad_2"
New-Item -ItemType Directory -Force -Path $destination | Out-Null
Expand-Archive -LiteralPath $archive -DestinationPath $destination -ErrorAction Stop
Remove-Item -LiteralPath $archive -Force -ErrorAction Stop
```

L'archive ZIP n'est supprimée qu'après la réussite de l'extraction. Les fichiers extraits restent dans `data\mvtec_ad_2`. Vérifie l'arborescence extraite et configure `ANOMALY_DATASET_DIR` pour pointer vers le dossier de la catégorie voulue si nécessaire. L'API attend notamment `train\good`, `validation\good`, `test_public\good`, `test_public\bad` et `test_public\ground_truth\bad`.

Le dataset n'est pas ajouté au dépôt Git : il est volumineux et reste soumis aux conditions de sa licence. MVTec AD 2 est distribué sous licence [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) ; l'utilisation commerciale n'est pas autorisée. Consulte la page officielle pour les conditions complètes et la citation scientifique.
