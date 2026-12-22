# Plan et tâches

Plan de travail tiré de [cadrage.md](cadrage.md). Rien n'est commencé. `@toi` : décision ou action de Léonard ;
`@ia` : un agent peut la faire et la vérifier seul ; `@attente(...)` : dépend d'un tiers. Taille : S (< 1 h),
M (une demi-journée), L (plusieurs jours).

Les tâches de chaque phase partent sur la fiche pm (`pm show ia-oncologie`) quand la phase précédente est close.

## Phase 0 — Décisions de cadrage

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T01 | Choisir l'architecture générale : modèles indépendants, encodeur partagé + têtes (recommandé), ou généraliste | @toi | S |
| T02 | Choisir la priorité : segmentation d'abord puis TNM (recommandé), tout en parallèle, ou fusion et TNM d'abord | @toi | S |
| T03 | Choisir la forme : modules Python + notebooks, interface graphique, ou recherche reproductible avec MLflow | @toi | S |
| T04 | Donner la mémoire GPU de la machine et l'accès Colab (gratuit, Pro) | @toi | S |
| T05 | Choisir le niveau d'autonomie du projet (`pm set ia-oncologie autonomy ...`) | @toi | S |

## Phase 1 — Données (semaines 1-2)

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T10 | Lire licences et conditions d'accès de BraTS, MSD, LIDC-IDRI, CAMELYON16, CPTAC ; noter dans `docs/donnees.md` ce qui demande une inscription ou un accord | @ia | M |
| T11 | S'inscrire aux jeux qui l'exigent (Synapse pour BraTS, accords TCIA) | @toi | S |
| T12 | Créer l'environnement Python (PyTorch, MONAI, TorchIO, SimpleITK, NiBabel) et figer les versions | @ia | S |
| T13 | Télécharger MSD Liver et MSD Brain (accès libre) dans `data/raw/` | @ia | M |
| T14 | Télécharger BraTS une fois l'accès obtenu | @attente(inscription BraTS) | M |
| T15 | Télécharger LIDC-IDRI (TCIA) | @ia | M |
| T16 | Scripts de conversion DICOM → NIfTI, contrôle d'orientation et d'espacement | @ia | M |
| T17 | Splits 70/15/15 par patient, fixés dans `data/splits/`, avec un test qui refuse un patient présent dans deux splits | @ia | S |
| T18 | Statistiques des jeux : volumes, espacements, classes, déséquilibre, taille des tumeurs | @ia | M |
| T19a | Archives Drive des jeux (skill drive-data-archives, montage d'ECV) : une archive tar par jeu dans `MyDrive/OncoImaging/data/`, `tools/get_datasets.sh`, envoi par rclone (remote `gdrive`) | @ia | M |
| T19b | Gabarit de notebook Colab : clone du dépôt, archive lue depuis le Drive monté puis extraite sur le disque local, reprise d'entraînement (modèle, optimiseur, scheduler, epoch, config), sorties synchronisées vers `MyDrive/OncoImaging/runs/` | @ia | M |
| T19 | Relire le pipeline de données, les splits et le montage Drive/Colab | @toi | S |

Livrable : pipeline de données reproductible.

## Phase 2 — Segmentation et détection (semaines 3-5)

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T20 | E1 : 3D U-Net MONAI sur BraTS (4 canaux), Dice / IoU / HD95 par région | @ia | L |
| T21 | E2 : nnU-Net sur BraTS, même split | @ia | L |
| T22 | E1 sur MSD Liver (fenêtrage CT foie) | @ia | L |
| T23 | E3 : Swin UNETR léger sur BraTS, si la mémoire le permet | @ia | L |
| T24 | Boîtes englobantes tirées des masques ; sensibilité de détection par lésion | @ia | M |
| T25 | Détection des nodules LIDC-IDRI (RetinaNet ou à partir de la segmentation) | @ia | L |
| T26 | Visualisation des prédictions et des erreurs (coupes, superpositions) | @ia | M |
| T27 | Tableau comparatif E1 / E2 / E3 et choix de la baseline | @toi | S |

Livrable : premiers modèles spécialisés.

## Phase 3 — Généralisation (semaines 6-8)

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T30 | E4 : transfert de l'encodeur BraTS vers MSD Liver, contre un entraînement de zéro | @ia | L |
| T31 | E5 : encodeur partagé, têtes par cancer, entraînement alterné | @ia | L |
| T32 | Adaptateurs par modalité (IRM, CT) et comparaison avec l'encodeur partagé seul | @ia | L |
| T33 | Comparaison inter-cancers et rapport de la phase | @ia | M |

Livrable : architecture généraliste expérimentale.

## Phase 4 — Multimodalité et TNM (semaines 9-11)

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T40 | Audit des données cliniques CPTAC/TCIA : stade disponible, type de stade (clinique, anatomopathologique, après traitement), version TNM, date, traitements | @ia | M |
| T41 | Choisir le ou les cancers assez documentés pour la stadification | @toi | S |
| T42 | Constituer le jeu de stadification : images, masques, caractéristiques radiologiques, clinique, stade de référence | @ia | L |
| T43 | E6 : fusion par cross-attention, contre early et late fusion | @ia | L |
| T44 | E7 / E8 : têtes T, N, M et stade propres au cancer, réponse « données insuffisantes » | @ia | L |
| T45 | Branche histologie sur CAMELYON16 (UNI ou ResNet, patchs) | @ia | L |

Livrable : premier prototype de stadification.

## Phase 5 — Évaluation (semaine 12)

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T50 | Validation externe sur une autre cohorte | @ia | M |
| T51 | Ablations : sans clinique, sans PET, sans cross-attention, sans préentraînement, sans segmentation préalable | @ia | L |
| T52 | Calibration (Brier, ECE), incertitude, détection hors distribution, contrôle qualité des images | @ia | M |
| T53 | Analyse des erreurs et Grad-CAM, avec ses limites | @ia | M |
| T54 | Rapport expérimental (TRIPOD+AI comme grille) et démonstrateur | @ia | L |
| T55 | Relire le rapport | @toi | M |

## En continu — Bibliographie (base paperdb `oncologie`)

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T60 | Rédiger les fiches des 39 articles déjà ingérés | @ia | M |
| T61 | Télécharger les 29 articles hors arXiv listés dans [bibliographie.md](bibliographie.md#à-télécharger-à-la-main) et les déposer dans `inbox/` avec leur .ris | @toi | M |
| T61b | Ingérer les PDF déposés et leur donner leurs axes | @ia | S |
| T62 | Articles de référence des jeux : MSD et BraTS 2021 ingérés ; BRATS 2015, LIDC-IDRI, CAMELYON16 et Duke dans T61 | fait | S |
| T63 | Relever dans `benchmarks.csv` les Dice publiés sur BraTS et MSD, pour situer nos baselines | @ia | M |
