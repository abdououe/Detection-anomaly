# Guide oral du projet — expliqué à partir du code

Ce guide est écrit pour une personne qui ne connaît pas le projet. Il suit une image de bout en bout et explique chaque notion au moment où elle apparaît dans le projet.

---

## 0. Ce que le projet fait

Le projet reçoit une image industrielle et cherche à répondre :

> Cette pièce semble-t-elle normale ou suspecte ?

Il compare trois méthodes :

1. une baseline classique avec des opérations OpenCV;
2. un autoencodeur convolutionnel;
3. PatchCore.

Il peut produire une décision, un score, une heatmap et des boîtes.

Une phrase de soutenance possible :

> « Nous avons réalisé un prototype de détection d’anomalies one-class. Le système apprend surtout à partir de pièces conformes, puis compare une nouvelle image à cette normalité. Nous avons comparé une baseline classique, un autoencodeur convolutionnel et PatchCore sur can, fabric et sheet_metal. »

---

## 1. Pourquoi ce projet utilise une approche one-class

Une classification classique apprendrait des classes comme « normale », « rayure », « fissure », « tache », etc.

Dans l'industrie, les défauts sont rares. Certains types peuvent être absents des données. Un nouveau défaut peut apparaître sans avoir été vu.

Le projet choisit donc une approche one-class :

- apprendre surtout les pièces normales;
- mesurer une différence ou une distance;
- signaler une pièce inhabituelle.

Dans une soutenance :

> « Nous n’essayons pas de reconnaître tous les défauts nommés. Nous modélisons la normalité à partir des pièces conformes, puis nous détectons les écarts. »

---

## 2. Comment les données sont organisées

Dans le dossier `data`, chaque catégorie contient :

- `train/good` : normales utilisées pour apprendre;
- `validation/good` : normales utilisées pour calibrer les seuils;
- `test_public/good` : normales utilisées pour mesurer les fausses alertes;
- `test_public/bad` : anomalies utilisées pour mesurer les défauts détectés;
- `test_public/ground_truth/bad` : masques indiquant la zone du défaut.

Les nombres locaux sont :

| Catégorie | train/good | validation/good | test good | test bad |
|---|---:|---:|---:|---:|
| can | 412 | 46 | 72 | 90 |
| fabric | 387 | 43 | 66 | 90 |
| sheet_metal | 137 | 19 | 24 | 90 |

### train/good

Pour la baseline, ces images construisent une référence normale.

Pour l’autoencodeur, elles servent à apprendre les reconstructions normales.

Pour PatchCore, elles alimentent la mémoire de représentations locales.

### validation/good

Ces images normales servent à choisir les seuils. Elles ne sont pas censées servir à apprendre les défauts.

Pour sheet_metal, seulement 19 normales de validation sont disponibles. Un seuil peut donc être plus fragile.

### test_public

Il contient à la fois normales et anomalies.

Dans les expériences précédentes, ce test public a été utilisé/reconsulté dans plusieurs essais. Il ne faut pas le présenter comme un test indépendant totalement intact.

---

## 3. Une image arrive dans l’application

### Interface

L’utilisateur ouvre `/ui`, choisit une catégorie, une version de seuil et une image.

L’interface peut exécuter les trois modèles sur la même image.

### Requête HTTP

Le navigateur envoie l’image au backend. FastAPI reçoit un fichier avec `multipart/form-data`.

FastAPI vérifie :

- que le fichier n’est pas vide;
- qu’il est bien une image;
- qu’il ne dépasse pas la limite;
- que la catégorie/modèle existe.

### Pillow

Pillow ouvre l’image.

Il corrige aussi l’orientation enregistrée dans les métadonnées EXIF de certains fichiers. EXIF est une information intégrée à une photo, comme l’orientation prise par l’appareil.

L’image est convertie en RGB, c’est-à-dire trois canaux rouge, vert et bleu.

### 512 × 240

L’image est redimensionnée à 512 × 240.

Pourquoi : tous les modèles doivent recevoir une taille connue et les cartes doivent être comparables.

**Conséquence :** redimensionner peut lisser les petits défauts ou changer l’échelle.

### Tenseur

PyTorch représente l’image sous forme numérique. Une image RGB devient trois plans : rouge, vert, bleu.

Les pixels passent approximativement de 0–255 à 0–1.

### Carte de score

Chaque modèle produit une carte 2D : chaque zone reçoit une valeur de suspicion.

### Score image

Le projet ne prend pas seulement le pixel maximal. Il calcule la moyenne des 0,1 % de pixels ayant les valeurs les plus élevées.

Pourquoi : un seul pixel bruité ne doit pas décider toute l’image.

Limite : un petit nombre de pixels très forts peut rester influent.

### Seuil

Le score est comparé à un seuil :

- sous le seuil : saine;
- au-dessus : anomalie.

### Heatmap

La carte de score est convertie en couleurs. Une zone rouge ou chaude indique une forte suspicion.

Une heatmap n’est pas une preuve automatique que chaque pixel rouge est un défaut.

### Boîtes

Les zones suspectes sont regroupées en boîtes candidates.

---

## 5. Prétraitement commun

### Lanczos

Lanczos est une méthode d’interpolation utilisée pour redimensionner l’image.

Elle tente de conserver davantage de détails qu’une interpolation très simple.

### RGB

RGB signifie rouge, vert, bleu. Certains filtres travaillent mieux sur une image couleur convertie en niveaux de gris.

### Normalisation

La baseline travaille sur les images redimensionnées. L’autoencodeur reçoit des pixels normalisés entre 0 et 1.

---

## 6. Filtres utilisés par la baseline classique

### Niveau de gris

La couleur est convertie en intensité.

Idée : la baseline veut analyser contraste, contours et variations locales.

Une couleur différente peut avoir la même intensité gris.

### CLAHE

CLAHE signifie Contrast Limited Adaptive Histogram Equalization : égalisation limitée du contraste adaptée à de petites zones.

Pourquoi :

- améliorer le contraste local;
- rendre une petite variation plus visible.

Limite :

- peut amplifier le bruit;
- peut modifier une texture normale.

Paramètres du projet : clip limit 2.0, grille 8×8.

### Gaussian blur

Gaussian blur lisse l’image.

Pourquoi :

- réduire le bruit doux.

Limite :

- peut lisser une petite rayure.

### Median blur

Median blur remplace chaque pixel par la médiane de ses voisins.

Exemple simplifié : [10,10,10,10,250] devient 10.

Pourquoi :

- supprimer une valeur isolée.

Limite :

- peut effacer un petit détail réel.

### Sobel

Sobel calcule les changements horizontaux et verticaux.

Une zone uniforme donne peu de variation. Un bord ou une rayure donne une réponse forte.

Dans le projet, on calcule les deux directions puis leur magnitude.

### Laplacien

Le Laplacien met en évidence les changements rapides autour d’un pixel.

Une texture complexe peut aussi produire des réponses fortes. Le filtre ne sait pas si cette texture est normale ou défectueuse.

### Histogramme

Le code découpe les niveaux d’intensité en 64 classes.

Il observe quelles intensités sont fréquentes ou rares par rapport aux normales.

### Otsu

Otsu cherche automatiquement un seuil pour séparer une carte en deux groupes.

Dans la baseline, la carte de score est normalisée puis Otsu peut produire un masque.

Limite : les distributions peuvent se chevaucher et rendre le seuil difficile.

### Opening

Opening réalise une érosion puis une dilatation.

Il enlève les petits objets isolés.

Risque : supprimer une petite anomalie.

### Closing

Closing réalise une dilatation puis une érosion.

Il ferme les petits trous.

Risque : fusionner des zones voisines.

### Ordre choisi dans le projet

```text
niveau de gris
-> CLAHE
-> Gaussian blur
-> Median blur
-> Sobel/Laplacien
-> histogramme
-> Otsu
-> opening/closing
```

Cet ordre n'est pas prouvé comme optimal pour toutes les données. C'est une baseline explicable et reproductible.

---

## 7. Baseline classique : fonctionnement complet

### Ce que le modèle apprend

Il construit une référence normale à partir des cartes suivantes :

- intensité filtrée;
- gradient Sobel;
- Laplacien.

Il apprend aussi un histogramme.

Pour chaque caractéristique, il calcule une moyenne normale et une variance normale.

### Comparaison d'une nouvelle image

Le code mesure combien une caractéristique nouvelle est éloignée de la normale.

Une variation faible peut être normale. Une variation forte peut être suspecte.

Les écarts sont normalisés avec l'écart-type. Un plancher évite qu'une variance très faible produise une division excessive.

### Combinaison du score

La baseline combine approximativement :

- 35 % intensité;
- 40 % gradient;
- 25 % Laplacien.

Puis elle ajoute un terme d'histogramme faible.

Enfin, elle lisse la carte avec Gaussian blur.

### Exemple oral simple

Imaginez une normale dont l'intensité moyenne est stable. Une nouvelle zone vaut beaucoup plus que cette moyenne. Si les voisines ont peu de variance normale, cet écart devient suspect.

Si les normales ont déjà une forte variance, le même écart peut être considéré moins exceptionnel.

### Exemple Sobel

Une zone uniforme produit peu de gradient. Une transition claire/foncée ou une rayure produit une forte réponse.

Le filtre sait détecter une transition, pas dire automatiquement que c'est une anomalie.

### Pourquoi la baseline peut échouer

- éclairage différent;
- pièce mal alignée;
- texture normale complexe;
- petit défaut faible;
- défaut effacé par les filtres;
- Otsu mal adapté;
- histogramme trop grossier.

### Résultats locaux

| Catégorie | AUROC | précision | rappel | F1 |
|---|---:|---:|---:|---:|
| can | 0,5577 | 0,5455 | 0,4000 | 0,4615 |
| fabric | 0,7768 | 0,8929 | 0,2778 | 0,4237 |
| sheet_metal | 0,7875 | 1,0000 | 0,4778 | 0,6466 |

---

## 8. Autoencodeur

### Principe

Un autoencodeur essaye de reconstruire une image.

Chemin :

```text
image -> encodeur -> représentation compacte -> décodeur -> reconstruction
```

L'encodeur résume l'image. Le décodeur essaie de la reconstruire.

### Architecture du projet

- encodeur : 3 → 32 → 64 → 128 → 256 canaux;
- décodeur : 256 → 128 → 64 → 32 → 3;
- ReLU;
- Sigmoid en sortie.

### ReLU

ReLU garde les valeurs positives et met les négatives à zéro.

### Sigmoid

Sigmoid rapproche les sorties vers une plage compatible avec les pixels normalisés.

### Perte L1

On mesure la différence absolue moyenne entre l'image originale et sa reconstruction.

Les poids sont appris avec Adam, learning rate 10^-3.

Une époque est un passage complet sur toutes les normales d'entraînement.

### Carte d'erreur

On calcule l'écart absolu entre entrée et reconstruction. Une zone mal reconstruite reçoit une suspicion plus forte.

Un lissage 5×5 est appliqué.

### Limites

L'autoencodeur peut :

- reconstruire correctement certains défauts;
- lisser les détails;
- être sensible à l'éclairage ou au fond;
- apprendre une reconstruction trop générale.

### Résultats locaux standard

| Catégorie | AUROC | précision | rappel | F1 |
|---|---:|---:|---:|---:|
| can | 0,5616 | 0,6667 | 0,1111 | 0,1905 |
| fabric | 0,5160 | 0,6250 | 0,1667 | 0,2632 |
| sheet_metal | 0,5264 | 0 | 0 | 0 |

---

## 9. PatchCore

### Principe

PatchCore transforme des zones locales d'images normales en vecteurs caractéristiques.

Ces vecteurs sont stockés dans une mémoire.

Pour une nouvelle image, chaque patch est comparé à la mémoire.

Si un patch est très loin de tous les patchs normaux, il est suspect.

### Patch

Un patch est une petite zone locale, représentée par un vecteur de valeurs numériques.

### ResNet-50

ResNet-50 est un réseau convolutif pré-entraîné sur ImageNet. Ses poids sont gelés dans le projet.

Gelé signifie qu'ils ne sont pas entraînés sur les données du projet.

Pourquoi l'utiliser : les couches pré-entraînées savent déjà reconnaître certains bords, textures et formes.

### Memory bank

La banque contient les vecteurs normaux.

Le projet limite cette banque à environ 2048 vecteurs tirés aléatoirement.

### Carte

Les scores patch sont regroupés sur une grille puis interpolés à 512×240.

### Avantages

- pas besoin d'étiquettes de défaut;
- analyse locale;
- localisation possible;
- adaptation à des anomalies inconnues.

### Limites

- mémoire potentiellement coûteuse;
- dépendance aux features pré-entraînées;
- ImageNet peut ne pas correspondre parfaitement;
- mémoire simplifiée;
- dépendance au seuil.

### Résultats locaux standard

| Catégorie | AUROC | précision | rappel | F1 |
|---|---:|---:|---:|---:|
| can | 0,5801 | 0,6792 | 0,4000 | 0,5035 |
| fabric | 0,7380 | 0,7778 | 0,2333 | 0,3590 |
| sheet_metal | 0,7079 | 0,8315 | 0,8222 | 0,8268 |

---

## 10. Comparaison des trois modèles

| Aspect | Baseline classique | Autoencodeur | PatchCore |
|---|---|---|---|
| Principe | caractéristiques/statistiques | reconstruction | distance locale |
| Interprétabilité | forte | moyenne | moyenne |
| Ressources | faibles | moyennes | mémoire/features |
| Défaut local | possible | possible | bon candidat |
| Principale limite | alignement/texture | reconstruction | mémoire/features |

Dans les runs standard locaux :

- can : PatchCore meilleure AUROC/F1;
- fabric : baseline meilleure AUROC;
- sheet_metal : PatchCore meilleur rappel/F1.

Ces résultats ne sont pas une validation indépendante.

---

## 11. Métriques

### Matrice de confusion

|  | Prédit normal | Prédit anomalie |
|---|---|---|
| Vrai normal | TN | FP |
| Vraie anomalie | FN | TP |

- TP : anomalie détectée;
- FN : anomalie manquée;
- FP : normale annoncée anomalie;
- TN : normale reconnue normale.

### Précision

Parmi les alertes, quelle proportion est correcte.

### Rappel

Parmi les vraies anomalies, quelle proportion est détectée.

Pour des pièces dangereuses, le rappel peut être considéré prioritaire.

### F1

Balance précision/rappel.

### Spécificité

Parmi les vraies normales, quelle proportion est reconnue normale.

### AUROC

Mesure la capacité de classement indépendamment d'un seuil unique.

Une AUROC 0,5 est proche du hasard.

Une bonne AUROC peut coexister avec un mauvais rappel si le seuil est mal placé.

### Pixel AUROC

Compare les scores des pixels aux masques ground truth.

---

## 12. Seuil

### 95e percentile

La valeur seuil est choisie à partir des scores des normales de validation.

Environ 95 % des normales sont sous cette valeur.

Limite : un seuil ne garantit pas le rappel.

### Triage

Certaines expériences utilisent :

- q95 : à vérifier;
- q99 : anomalie probable.

Ce ne sont pas des probabilités.

### Rappel optimal local

Certaines expériences cherchent un seuil donnant rappel test 100 %. Le seuil est alors choisi sur le test public.

C'est exploratoire et peut surestimer la performance.

### Exemple de compromis

Si le seuil baisse, davantage d'anomalies sont détectées, mais davantage de normales peuvent être alertées.

Rappel 100 % sur un petit échantillon ne garantit pas rappel 100 % sur de nouvelles pièces.

---

## 13. FastAPI, interface et XAI

### FastAPI

Framework Python qui expose des routes HTTP.

### Uvicorn

Serveur qui exécute FastAPI.

### Routes principales

- `/` redirige vers `/ui`;
- `/ui` affiche l'interface;
- `/health` vérifie le service;
- `/models` liste les modèles;
- `/train` démarre un entraînement;
- `/jobs/{job_id}` suit un job;
- `/evaluate` compare les modèles;
- `/predict/{model_name}` prédit une image;
- `/ui/predict` sert l'interface trois modèles.

### multipart/form-data

Format HTTP pour envoyer un fichier image.

### JSON

Format des réponses : décision, score, seuil, heatmap base64, boîtes.

### Base64

Encode une image binaire en texte pour l'inclure dans JSON.

### Interface trois cartes

Une image est envoyée une fois. L'interface appelle les trois modèles et affiche une carte par modèle.

### XAI

XAI signifie intelligence artificielle explicable.

La heatmap et les boîtes sont des explications locales.

Elles montrent les zones de score élevé. Elles ne prouvent pas causalement que ces pixels sont exactement le défaut.

---

## 14. Résultats conservateurs locaux

### Sheet_metal

Dans une expérience seuil conservateur :

- rappel test 76/76 = 100 %;
- 38/48 normales faussement rejetées;
- précision 66,67 %;
- spécificité 20,83 %.

Ce test est non indépendant.

### PatchCore multi-seeds sheet_metal

Sur trois seeds :

- seed 42 rappel 82,22 %;
- seed 43 rappel 53,33 %;
- seed 44 rappel 58,89 %.

Cela montre une forte variation selon le seed mémoire.

---

## 15. Limites

- test public réutilisé;
- petits jeux de validation;
- test non indépendant;
- peu d'anomalies de calibration;
- résultats seed-dépendants;
- défauts futurs inconnus;
- pas de garantie rappel 100 % production;
- API locale non durcie pour production;
- pas de revue sécurité complète.

---

## 16. Questions du jury

### Pourquoi one-class?

Les défauts sont rares et imprévisibles.

### Pourquoi trois modèles?

Comparer une baseline explicable, une reconstruction et une mémoire de patches.

### Pourquoi CLAHE?

Améliorer le contraste local.

### Pourquoi Gaussian puis Median?

Réduire deux types de bruit ou valeurs isolées.

### Pourquoi Sobel/Laplacien?

Détecter contours et changements rapides.

### Pourquoi PatchCore?

Comparer des zones locales aux normales peut détecter des anomalies inconnues.

### Pourquoi rappel 100 % est difficile?

Petit échantillon, défauts nouveaux, seuil conservateur et beaucoup de fausses alertes.

### Pourquoi AUROC peut être bonne avec rappel faible?

AUROC mesure le classement global. Le rappel dépend du seuil.

### Pourquoi ne pas simplement baisser le seuil?

Cela peut alerter presque toutes les normales.

### Que reste-t-il?

Jeu indépendant, données représentatives, plusieurs seeds/splits, borne statistique, revue sécurité.

---

## 17. Conclusion à dire

> « Le projet est un prototype académique complet. Il transforme une image industrielle en score, heatmap et décision, puis compare une baseline classique, un autoencodeur et PatchCore. Les résultats locaux montrent des compromis entre rappel, précision et fausses alertes. Ils ne constituent pas une validation industrielle indépendante. Avant production, il faudrait un jeu externe, une validation par catégorie et par défaut, des mesures sur plusieurs seeds/splits et une politique fail-safe. »
