from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "GUIDE_COMPLET_JURY.pdf"
FONT = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")


def main() -> int:
    pdfmetrics.registerFont(TTFont("Arial", str(FONT)))
    pdfmetrics.registerFont(TTFont("Arial-Bold", str(FONT_BOLD)))

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleFR", parent=styles["Title"], fontName="Arial-Bold", fontSize=22, leading=26, alignment=TA_CENTER, textColor=colors.HexColor("#172033"), spaceAfter=18))
    styles.add(ParagraphStyle(name="H1FR", parent=styles["Heading1"], fontName="Arial-Bold", fontSize=16, leading=20, textColor=colors.HexColor("#155eef"), spaceBefore=12, spaceAfter=8))
    styles.add(ParagraphStyle(name="H2FR", parent=styles["Heading2"], fontName="Arial-Bold", fontSize=12, leading=15, textColor=colors.HexColor("#172033"), spaceBefore=8, spaceAfter=5))
    styles.add(ParagraphStyle(name="BodyFR", parent=styles["BodyText"], fontName="Arial", fontSize=9.2, leading=13, spaceAfter=6))
    styles.add(ParagraphStyle(name="SmallFR", parent=styles["BodyText"], fontName="Arial", fontSize=7.7, leading=10, spaceAfter=4))
    styles.add(ParagraphStyle(name="BoxFR", parent=styles["BodyText"], fontName="Arial", fontSize=8.8, leading=12, backColor=colors.HexColor("#eef4ff"), borderPadding=8, borderColor=colors.HexColor("#b6ccff"), borderWidth=0.5))

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="Guide complet du projet — Détection d'anomalies industrielles",
        author="Projet académique",
    )

    story = []

    def p(text: str, style="BodyFR") -> None:
        story.append(Paragraph(text, styles[style]))

    def h1(text: str) -> None:
        story.append(Paragraph(text, styles["H1FR"]))

    def h2(text: str) -> None:
        story.append(Paragraph(text, styles["H2FR"]))

    def table(headers: list[str], rows: list[list[str]], widths: list[float] | None = None) -> None:
        data = [[Paragraph(str(v), styles["SmallFR"]) for v in headers]]
        for row in rows:
            data.append([Paragraph(str(v), styles["SmallFR"]) for v in row])
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#155eef")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Arial-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b8c2d1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.extend([t, Spacer(1, 8)])

    story.append(Spacer(1, 2 * cm))
    story.append(Paragraph("Guide complet du projet", styles["TitleFR"]))
    story.append(Paragraph("Détection d'anomalies industrielles par deep learning", styles["TitleFR"]))
    story.append(Spacer(1, 1 * cm))
    p("Document de préparation au jury — niveau débutant à avancé", "BoxFR")
    p("Projet basé sur MVTec AD 2 avec les catégories can, fabric et sheet_metal. Ce guide est conçu pour être lu en 2 à 3 heures; il couvre les concepts, les fichiers, les modèles, les métriques, les choix techniques, les limites et les questions probables.")
    p("Date : 19 décembre 2026", "SmallFR")
    story.append(PageBreak())

    h1("1. Comment utiliser ce guide")
    p("<b>Objectif :</b> être capable d'expliquer le projet de bout en bout, même si vous n'avez pas personnellement écrit chaque ligne.")
    p("<b>Plan de lecture rapide (45 à 60 minutes) :</b> sections 2, 3, 5, 7, 9, 10, 13 et 14.")
    p("<b>Plan complet (2 à 3 heures) :</b> lire les sections dans l'ordre, puis réciter les définitions dans vos propres mots.")
    p("<b>Règle orale :</b> ne dites jamais « 100 % garanti ». Dites « rappel observé à 100 % sur cet échantillon local » et ajoutez la limite des données.")
    h2("Les 10 phrases à connaître")
    p("1. Il s'agit d'une détection d'anomalies one-class : le modèle apprend principalement les pièces conformes.")
    p("2. Le système doit repérer des défauts rares ou inconnus sans disposer d'une liste exhaustive.")
    p("3. Trois méthodes sont comparées : une baseline classique, un autoencodeur convolutionnel et PatchCore.")
    p("4. Les images sont redimensionnées à 512 × 240.")
    p("5. Les cartes de scores servent à localiser les zones suspectes.")
    p("6. Le seuil est calibré sur des normales de validation.")
    p("7. AUROC mesure le classement global, rappel mesure les anomalies détectées, précision mesure les alertes justes.")
    p("8. Rappel 100 % local ne signifie pas rappel 100 % en production.")
    p("9. FastAPI expose entraînement, comparaison, prédiction et interface web.")
    p("10. Les résultats actuels restent exploratoires et non validés indépendamment.")
    story.append(PageBreak())

    h1("2. Sujet, problème et objectif")
    p("L'application vise à détecter des défauts industriels à partir d'images : rayures, fissures, déformations, taches ou pièces manquantes. Dans l'industrie, les défauts peuvent être rares et variés. Il est donc difficile de constituer un jeu équilibré contenant tous les défauts possibles.")
    p("Une approche supervisée classique apprendrait « défaut A », « défaut B », etc. Une approche one-class apprend surtout la normalité. Elle estime à quoi ressemble une pièce conforme, puis signale les écarts.")
    h2("Différence anomalie / classification")
    p("<b>Classification supervisée :</b> on fournit des exemples de chaque classe.")
    p("<b>Détection d'anomalies one-class :</b> on entraîne surtout sur les normales; les anomalies servent surtout à tester ou calibrer.")
    h2("Entrées et sorties")
    p("Entrée : une image. Sortie : une décision saine/anomalie, un score, une carte de chaleur, éventuellement des boîtes, selon la méthode.")
    p("Dans l'interface actuelle, une image est envoyée une fois et les trois modèles donnent chacun une carte.")
    h2("Pourquoi ce sujet est difficile")
    p("Une normale peut varier avec l'éclairage, la position, la texture ou la caméra. Une anomalie peut être petite. Le modèle doit distinguer « variation normale » et « défaut réel ». Un seuil trop bas augmente les fausses alertes; trop haut augmente les défauts manqués.")
    story.append(PageBreak())

    h1("3. Dataset et organisation")
    p("Le projet utilise trois catégories locales : can, fabric et sheet_metal.")
    p("Les dossiers attendus suivent une structure proche de : train/good, validation/good, test_public/good, test_public/bad, test_public/ground_truth/bad.")
    table(["Catégorie", "train/good", "validation/good", "test_public good", "test_public bad"], [
        ["can", "412", "46", "72", "90"],
        ["fabric", "387", "43", "66", "90"],
        ["sheet_metal", "137", "19", "24", "90"],
    ], [3.0 * cm, 2.6 * cm, 2.6 * cm, 3.0 * cm, 3.0 * cm])
    h2("train/good")
    p("Images normales utilisées pour apprendre la référence. Pour les modèles one-class, elles ne doivent pas contenir d'anomalies.")
    h2("validation/good")
    p("Images normales utilisées pour calibrer les seuils sans regarder les anomalies.")
    h2("test_public")
    p("Images normales (good) et anomalies (bad) utilisées pour mesurer les performances locales. Dans les expériences actuelles, ce test a été consulté/reutilisé et n'est donc pas indépendant.")
    h2("ground_truth/bad")
    p("Masques pixel indiquant les zones anormales. Ils servent aux métriques/localisation pixel.")
    h2("MVTec AD 2")
    p("MVTec AD est un jeu de référence industriel pour détection d'anomalies. Le dossier local est une adaptation personnalisée avec catégories can/fabric/sheet_metal.")
    h2("Train / validation / test")
    p("L'entraînement apprend. La validation choisit les seuils/hyperparamètres. Le test doit rester indépendant pour estimer les performances finales.")
    story.append(PageBreak())

    h1("4. Prétraitement")
    p("Avant les modèles, les images sont converties RGB, orientées selon EXIF, redimensionnées à 512 × 240 et normalisées.")
    h2("Pourquoi 512 × 240")
    p("Il s'agit d'une résolution fixe choisie dans le code pour uniformiser les tenseurs, cartes et artefacts.")
    h2("Tensor")
    p("Un tensor est une structure numérique multidimensionnelle. Une image RGB devient typiquement [3, 240, 512] : 3 canaux, hauteur, largeur.")
    h2("RGB")
    p("RGB signifie rouge, vert, bleu. Les trois couches sont converties en tenseur PyTorch.")
    h2("Normalisation")
    p("Les valeurs pixels [0,255] sont divisées par 255 pour passer dans [0,1].")
    h2("LANCZOS")
    p("Méthode de redimensionnement utilisée par PIL. Elle offre une interpolation plus fine que un simple nearest-neighbor.")
    h2("Prétraitement de la baseline classique")
    p("Niveaux de gris → CLAHE → Gaussian blur → Median blur → Sobel → Laplacien → histogramme → seuillage/ morphologie.")
    h2("CLAHE")
    p("Contraste adaptatif limité par tuiles (tileGridSize 8×8). Il améliore le contraste local sans amplifier trop fortement le bruit.")
    h2("Gaussian / Median")
    p("Gaussian blur réduit le bruit doux. Median blur préserve mieux les contours et enlève les impulsions isolées.")
    h2("Sobel / Laplacien")
    p("Sobel estime les gradients horizontaux/verticaux. Laplacien mesure les variations locales du second ordre.")
    h2("Otsu")
    p("Otsu choisit automatiquement un seuil séparant deux distributions de niveaux de gris.")
    h2("Morphologie")
    p("Opening enlève les petits objets; closing ferme les trous. Elles servent à nettoyer les masques binaires.")
    story.append(PageBreak())

    h1("5. Score image et localisation")
    p("Chaque modèle produit une carte de scores où chaque pixel indique une suspicion d'anomalie.")
    h2("Top 0,1 %")
    p("Le score image est la moyenne des 0,1 % de pixels ayant les scores les plus élevés. Ce choix évite qu'une seule image soit décidée par un seul pixel maximal.")
    h2("Pourquoi pas seulement le maximum")
    p("Le maximum peut être sensible à un pixel isolé, du bruit ou une petite erreur numérique.")
    h2("Heatmap")
    p("La carte est convertie en couleur (Jet) et encodée en base64 PNG. Rouge indique généralement une suspicion forte.")
    h2("Boîtes")
    p("Les composants connexes dépassant un seuil sont transformés en boîtes englobantes.")
    h2("Composant connexe")
    p("Un ensemble de pixels voisins. La localisation cherche les zones cohérentes plutôt que des pixels isolés.")
    story.append(PageBreak())

    h1("6. Baseline classique")
    p("La baseline classique est non profondément apprenante dans le sens profond; elle apprend des statistiques normales à partir de caractéristiques calculées.")
    h2("Entraînement")
    p("Elle accumule une moyenne et une variance des caractéristiques normales : intensité filtrée, magnitude des gradients, Laplacien et histogramme.")
    h2("Prédiction")
    p("Pour une nouvelle image, elle calcule les mêmes caractéristiques et mesure l'écart normalisé à la référence.")
    h2("Avantages")
    p("Rapide, interprétable, peu dépendante du GPU, utile comme baseline.")
    h2("Limites")
    p("Peu flexible pour textures complexes; sensible à l'alignement/éclairage; les caractéristiques construites à la main peuvent manquer des anomalies.")
    h2("Résultats standard")
    table(["Catégorie", "AUROC", "Précision", "Rappel", "F1"], [
        ["can", "0,5577", "0,5455", "0,4000", "0,4615"],
        ["fabric", "0,7768", "0,8929", "0,2778", "0,4237"],
        ["sheet_metal", "0,7875", "1,0000", "0,4778", "0,6466"],
    ], [3.5 * cm, 2.5 * cm, 3.0 * cm, 2.5 * cm, 2.5 * cm])
    story.append(PageBreak())

    h1("7. Autoencodeur convolutionnel")
    p("Un autoencodeur encode une image dans une représentation compacte puis essaie de la reconstruire.")
    h2("Architecture")
    p("Encodeur : 4 couches convolutionnelles 32,64,128,256, stride 2. Décodeur : 4 couches transposées, retour à 32,64,128 puis 3 canaux avec Sigmoid.")
    h2("Pourquoi Sigmoid")
    p("Le signal est normalisé entre 0 et 1, donc Sigmoid donne des sorties dans la même plage.")
    h2("Perte L1")
    p("L1 calcule la valeur absolue moyenne entre l'entrée et sa reconstruction. Une erreur élevée peut signaler une anomalie.")
    h2("Adam")
    p("Optimiseur adaptatif utilisé pour mettre à jour les poids. Learning rate : 10^-3.")
    h2("Époques")
    p("Une époque représente un passage complet sur toutes les normales d'entraînement. L'expérience utilise 20 époques.")
    h2("Map d'erreur")
    p("Le module calcule l'écart absolu entre entrée/reconstruction, moyenne sur les canaux, puis pool lisse sur 5×5.")
    h2("Limites")
    p("Peut reconstruire certains défauts ou flouter les détails. Résultats faibles avec seuil 95e percentile.")
    table(["Catégorie", "AUROC", "Précision", "Rappel", "F1"], [
        ["can", "0,5616", "0,6667", "0,1111", "0,1905"],
        ["fabric", "0,5160", "0,6250", "0,1667", "0,2632"],
        ["sheet_metal", "0,5264", "0,0000", "0,0000", "0,0000"],
    ], [3.5 * cm, 2.5 * cm, 3.0 * cm, 2.5 * cm, 2.5 * cm])
    story.append(PageBreak())

    h1("8. PatchCore")
    p("PatchCore représente les images normales par des vecteurs issus de patches. Il construit une mémoire, puis mesure la distance d'une nouvelle image aux patches normaux.")
    h2("ResNet-50")
    p("ResNet est un réseau convolutif pré-entraîné sur ImageNet. ResNet-50 est une variante à 50 couches. Dans ce projet, les paramètres sont gelés.")
    h2("Features")
    p("Les sorties intermédiaires résument des textures/formes locales. Le projet utilise les couches jusqu'à layer2 et adapte les cartes en 15×32.")
    h2("Memory bank")
    p("Banque de vecteurs représentant les patches normaux. Chaque patch est un vecteur de 128 dimensions.")
    h2("Échantillonnage")
    p("Au plus 2048 vecteurs sont sélectionnés aléatoirement avec une seed fixe pour limiter mémoire/temps.")
    h2("Distance")
    p("Pour chaque patch test, PyTorch cdist calcule la distance aux vecteurs mémoire. Le plus proche donne une distance minimale.")
    h2("Score")
    p("Plus le patch est loin de tous les patches normaux, plus il est suspect.")
    h2("Avantages")
    p("Pas d'entraînement fin sur les défauts; bonne adaptation à des anomalies inconnues; localisation naturelle.")
    h2("Limites")
    p("Mémoire coûteuse; pré-entraînement ImageNet peut ne pas correspondre parfaitement; seuil fragile; simplification pédagogique.")
    table(["Catégorie", "AUROC", "Précision", "Rappel", "F1"], [
        ["can", "0,5801", "0,6792", "0,4000", "0,5035"],
        ["fabric", "0,7380", "0,7778", "0,2333", "0,3590"],
        ["sheet_metal", "0,7079", "0,8315", "0,8222", "0,8268"],
    ], [3.5 * cm, 2.5 * cm, 3.0 * cm, 2.5 * cm, 2.5 * cm])
    story.append(PageBreak())

    h1("9. Seuils et calibration")
    p("Les modèles donnent des scores continus. Pour décider, il faut un seuil.")
    h2("Seuil standard 95e percentile")
    p("Dans une comparaison standard, on trie les scores des normales de validation et on prend 95 % : 95 % des normales devraient être en dessous.")
    h2("Quantile")
    p("Le quantile 95 sépare les 95 % plus faibles des 5 % plus forts.")
    h2("Triage")
    p("Dans certains essais, 95e percentile = zone à vérifier; 99e percentile = anomalie probable.")
    h2("Seuil rappel optimal")
    p("La version exploratoire utilise des anomalies du test pour trouver un seuil atteignant rappel test 100 %. Cette procédure observe le test pour choisir le seuil : fuite de validation/test.")
    h2("Pourquoi cette méthode n'est pas acceptable pour validation")
    p("Le seuil est adapté aux mêmes anomalies qui servent à mesurer. Le rappel peut être gonflé ou non transférable.")
    h2("Fail-safe")
    p("Sans validation indépendante, les spécialistes renvoient inspection obligatoire plutôt qu'une décision normale.")
    story.append(PageBreak())

    h1("10. Métriques expliquées")
    h2("Matrice de confusion")
    p("TP : anomalies détectées. FN : anomalies manquées. FP : normales annoncées anomalies. TN : normales correctement reconnues.")
    h2("Précision")
    p("TP / (TP + FP). Parmi les alertes, quelle proportion est correcte.")
    h2("Rappel")
    p("TP / (TP + FN). Parmi les vraies anomalies, quelle proportion est détectée.")
    h2("F1")
    p("2 × précision × rappel / (précision + rappel). Moyenne harmonique.")
    h2("AUROC")
    p("Aire sous la courbe ROC. Mesure la capacité à classer une anomalie avant une normale indépendamment d'un seuil.")
    h2("ROC")
    p("Courbe taux de vrais positifs contre taux de faux positifs pour tous les seuils.")
    h2("Pixel AUROC")
    p("Évaluation des scores pixels contre masques. Ici la mesure est échantillonnée.")
    h2("Spécificité")
    p("TN / (TN + FP). Proportion de normales non alertées.")
    h2("Borne basse Wilson")
    p("Intervalle approximatif pour estimer une borne d'un taux avec peu d'exemples.")
    h2("Lien sécurité")
    p("Rappel 100 % sur un échantillon ne prouve pas 100 % sur toutes les pièces futures.")
    story.append(PageBreak())

    h1("11. Résultats majeurs actuels")
    h2("Résultats standard")
    p("Can : PatchCore meilleur dans cette comparaison, rappel 40 %. Fabric : classique meilleure AUROC, rappel 27,78 %. Sheet_metal : PatchCore rappel 82,22 %, F1 82,68 %.")
    h2("PatchCore spécialisé/triage")
    p("Avec anomalie + à vérifier comptés comme alerte : sheet_metal rappel combiné 57,78 %, précision 94,55 %, F1 71,72 %.")
    h2("Seuil conservateur sheet_metal")
    p("Dans l'expérience exploratoire, seuil 0,355 : rappel test 76/76 = 100 %, précision 66,67 %, 38/48 normales rejetées/faussement alertées.")
    h2("Can/fabric")
    p("Le seuil local peut atteindre rappel test élevé avec beaucoup de fausses alertes. Les expériences ne donnent pas rappel 100 % indépendant.")
    h2("Multi-seeds PatchCore sheet_metal")
    p("Seeds 42,43,44 : rappel 82,22 %, 53,33 %, 58,89 %; moyenne 64,81 %, écart-type 12,52 %.")
    h2("Augmentation")
    p("Une augmentation simple a dégradé can; elle a légèrement amélioré l'AUROC fabric/sheet_metal dans certains runs mais dégradé rappel.")
    h2("Ensemble")
    p("Le seuil ensemble de validation donne des rappels exploratoires can 50 %, fabric 44,44 %, sheet_metal 45,56 %.")
    h2("Ce que cela signifie")
    p("Les scores ne sont pas solides pour une validation industrielle. Ils servent à comprendre les compromis.")
    story.append(PageBreak())

    h1("12. Technologies")
    h2("Python")
    p("Langage utilisé pour données, modèles, API et scripts.")
    h2("PyTorch")
    p("Bibliothèque de deep learning : tenseurs, GPU/CPU, couches réseau, gradients et rétropropagation.")
    h2("torchvision")
    p("Outils images/modèles pré-entraînés, notamment ResNet-50.")
    h2("NumPy")
    p("Calcul matriciel/tableaux.")
    h2("Pillow")
    p("Ouverture, conversion, rotation et sauvegarde d'images.")
    h2("OpenCV")
    p("Prétraitement et morphologie : CLAHE, filtres, Sobel, composantes connexes, heatmaps.")
    h2("scikit-learn")
    p("Métriques AUROC, précision, rappel, F1.")
    h2("FastAPI")
    p("Framework web Python pour créer les endpoints REST.")
    h2("Uvicorn")
    p("Serveur ASGI exécutant FastAPI.")
    h2("Pydantic")
    p("Validation/sérialisation des données d'entrée et réponses.")
    h2("multipart/form-data")
    p("Format HTTP pour envoyer un fichier image avec une requête.")
    h2("Base64")
    p("Encodage texte permettant d'inclure l'image PNG dans JSON.")
    h2("JSON")
    p("Format d'échange lisible utilisé pour résultats, seuils, rapports.")
    h2("HTML/CSS/JavaScript")
    p("Interface locale dans api.py; JS envoie une requête pour chaque modèle et affiche trois cartes.")
    h2("Virtual environment")
    p(".venv isole les packages du projet.")
    h2("Git")
    p("Versionnement des fichiers.")
    story.append(PageBreak())

    h1("13. FastAPI, routes et interface")
    h2("GET /")
    p("Redirige vers /ui.")
    h2("GET /ui")
    p("Retourne l'interface HTML.")
    h2("GET /health")
    p("Indique si l'application répond.")
    h2("GET /models")
    p("Liste les modèles disponibles et leurs artefacts.")
    h2("POST /train")
    p("Démarre un entraînement différé en arrière-plan.")
    h2("GET /jobs/{job_id}")
    p("Retourne statut/progress d'un job.")
    h2("POST /evaluate")
    p("Lance une comparaison.")
    h2("POST /predict/{model_name}")
    p("Prédit sur une image.")
    h2("POST /ui/predict")
    p("Endpoint utilisé par l'interface pour une catégorie, un modèle et une version de seuil.")
    h2("GET /deployment-status")
    p("Expose un statut fail-safe de déploiement.")
    h2("Reload")
    p("Uvicorn --reload surveille les changements Python et recharge le serveur.")
    h2("404 à la racine")
    p("Avant la redirection, / retournait 404; l'ajout de GET / redirige vers /ui.")
    h2("Interface trois cartes")
    p("Une image est uploadée une fois. JavaScript appelle le backend pour classical, autoencoder et patchcore et affiche trois heatmaps.")
    h2("Deux versions")
    p("Standard : seuil validation/good. Rappel optimal : seuil issu du balayage test exploratoire.")
    story.append(PageBreak())

    h1("14. Code important")
    h2("anomaly_models.py")
    p("Contient resize, tensors, datasets, modèles, entraînement, seuils, scoring et évaluation.")
    h2("ImagePathDataset")
    p("Charge les chemins, précharge les images dans une liste et fournit les tensors au DataLoader.")
    h2("ConvAutoencoder")
    p("Architecture encodeur/décodeur convolutionnelle.")
    h2("ResNetFeatureExtractor")
    p("Charge ResNet-50 pré-entraîné, gèle les poids et extrait les features intermédiaires.")
    h2("PatchCoreScorer")
    p("Stocke extractor et memory_bank; calcule les distances.")
    h2("train_scorer")
    p("Selon kind, entraîne baseline, autoencodeur ou PatchCore.")
    h2("calibrate_thresholds")
    p("Calcule seuil image/pixel sur validation.")
    h2("evaluate_public_test")
    p("Évalue AUROC, précision, rappel, F1, pixel AUROC échantillonné, FP/FN.")
    h2("api.py")
    p("Routes, cache des modèles, upload, heatmap, seuils, interface.")
    h2("tests/")
    p("Tests unitaires API/modèles.")
    h2("artifacts/")
    p("Poids, seuils, résultats, rapports.")
    h2("requirements.txt")
    p("Dépendances principales.")
    story.append(PageBreak())

    h1("15. Limites et biais")
    p("Résultats exploratoires : test public consulté/reutilisé dans plusieurs expériences.")
    p("Validation/good ne contient pas forcément assez d'exemples.")
    p("Test public local peut ne pas représenter la production.")
    p("Peu d'anomalies en calibration peut rendre les seuils instables.")
    p("Rappel 100 % sur un jeu n'est pas une garantie.")
    p("Variabilité seeds/thresholds.")
    p("Images privées/test_private présentes dans certains dossiers mais non utilisées ou non documentées dans les rapports principaux.")
    p("Seuil recall optimal choisi sur le test est une fuite de validation/test.")
    p("Score 0,1 % peut être sensible à un petit nombre de pixels.")
    p("PatchCore simplifié mémoire aléatoire 2048.")
    p("Pas d'authentification/HTTPS durci pour une utilisation industrielle.")
    p("Pas de revue qualité/sécurité.")
    p("Pas de données indépendantes intactes.")
    story.append(PageBreak())

    h1("16. Ce qui a été amélioré localement")
    p("Prétraitement CLAHE/alignment pour des outils locaux.")
    p("Défauts synthétiques hors test.")
    p("Augmentation normale testée.")
    p("Paramètre memory_seed.")
    p("Multi-seeds sheet_metal.")
    p("Courbes ROC/PR et listes FP/FN.")
    p("Balayages recall/spécificité.")
    p("Ensemble normalisé.")
    p("Interface trois modèles.")
    h2("Résultat des augmentations")
    p("La première augmentation n'a pas été gagnante globalement : can rappel 12,22 %; elle améliorait légèrement l'AUROC de fabric/sheet_metal dans certains runs mais pas le rappel.")
    h2("Résultat multi-seeds")
    p("sheet_metal seeds 42,43,44 : moyennes AUROC 76,50 %, précision 92,49 %, rappel 64,81 %, F1 74,95 %. Forte variance.")
    h2("Ensemble")
    p("can rappel 50 %, fabric 44,44 %, sheet_metal 45,56 % dans l'expérience seuil validation.")
    story.append(PageBreak())

    h1("17. XAI")
    p("XAI signifie Explainable AI : rendre les décisions compréhensibles.")
    p("Heatmap/boîtes sont des outils XAI locaux.")
    p("Une heatmap ne prouve pas la causalité; elle montre une carte de score.")
    p("Les questions « pourquoi anomalie » peuvent être répondues par zones fortes.")
    p("Ne pas confondre « explicable » et « certain ».")
    story.append(PageBreak())

    h1("18. Réponses aux questions probables du jury")
    h2("Pourquoi ce projet")
    p("Détection one-class adaptée aux défauts rares/variés.")
    h2("Pourquoi trois modèles")
    p("Comparer une baseline simple, une reconstruction et une méthode mémoire/patch.")
    h2("Pourquoi PatchCore")
    p("Bon candidat pour anomalies inconnues; distances aux patches normaux.")
    h2("Pourquoi pas seulement rappel")
    p("Un seuil peut atteindre rappel élevé en alertant presque toutes les normales.")
    h2("Pourquoi 95e percentile")
    p("Convention de calibration sur normales, sans utiliser les anomalies.")
    h2("Pourquoi rappeler 100 % est difficile")
    p("Population finie, défauts inconnus, petit échantillon, variance, fausses alertes.")
    h2("Pourquoi le test public n'est pas indépendant")
    p("Il a été consulté pour choix de seuil/expériences antérieures.")
    h2("Différence calibration/test")
    p("Calibration choisit/hyperparamètres/seuil; test estime après choix.")
    h2("Pourquoi F1")
    p("Balance précision/rappel.")
    h2("Pourquoi AUROC")
    p("Mesure du classement indépendant du seuil.")
    h2("Pourquoi fail-safe")
    p("Une pièce non démontrée sûre doit être inspectée/rejetée.")
    h2("Pourquoi pas 100 % garanti")
    p("Impossible de prouver sur les données actuelles; défauts futurs inconnus.")
    h2("Que reste-t-il")
    p("Validation externe, données indépendantes, multi-seeds/splits, configuration PatchCore, analyse sécurité.")
    h2("Quel est le meilleur modèle")
    p("Dans les comparaisons standard : PatchCore pour can/sheet_metal en rappel/F1, classique meilleure AUROC fabrication; selon métrique/catégorie.")
    h2("Pourquoi les tests passent")
    p("Les tests vérifient les composants logiciel; ils ne prouvent pas performance industrielle.")
    story.append(PageBreak())

    h1("19. Plan 2 à 3 heures")
    h2("0 à 30 minutes")
    p("Lire sujet, dataset, train/validation/test, one-class.")
    h2("30 à 60 minutes")
    p("Étudier baseline classique, prétraitement, cartes.")
    h2("60 à 90 minutes")
    p("Étudier autoencodeur et PatchCore.")
    h2("90 à 120 minutes")
    p("Métriques, seuils, résultats, limites.")
    h2("120 à 150 minutes")
    p("FastAPI, interface, erreurs de jury.")
    h2("Derniers 30 minutes")
    p("Répéter les 10 phrases; préparer 5 transparents.")
    h2("Slides suggérées")
    p("1 sujet/données; 2 pipeline; 3 baseline; 4 autoencodeur; 5 PatchCore; 6 métriques; 7 résultats; 8 interface; 9 limites; 10 conclusion.")
    story.append(PageBreak())

    h1("20. Conclusion pour soutenance")
    p("Le projet est un prototype académique de détection d'anomalies industrielles. Il combine trois approches, une API FastAPI, une interface et une analyse des limites.")
    p("Il est important de présenter les résultats comme exploratoires. Les données locales ne permettent pas une validation indépendante ni une garantie industriel.")
    p("Une conclusion crédible : le modèle permet de comparer et de localiser des anomalies, mais les résultats actuels ne suffisent pas pour une mise en production de sécurité.")
    p("Si le jury demande le meilleur modèle : expliquer qu'il dépend de la catégorie/métrique et que PatchCore est intéressant pour sheet_metal/can selon les résultats, tandis que la baseline classique est forte sur fabric AUROC.")
    p("Si le jury demande rappel 100 % : préciser qu'il faut seuil conservateur, inspection obligatoire, données indépendantes et couverture exhaustive; rappel observé ne suffit pas.")

    doc.build(story)
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
