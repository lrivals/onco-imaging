# Plan et tâches

Plan de travail tiré de [cadrage.md](cadrage.md). Rien n'est commencé. `@toi` : décision ou action de Léonard ;
`@ia` : un agent peut la faire et la vérifier seul ; `@attente(...)` : dépend d'un tiers. Taille : S (< 1 h),
M (une demi-journée), L (plusieurs jours).

Les tâches de chaque phase passent sur la fiche de suivi du projet quand la phase précédente est close.

Protocoles des expériences des phases 2 et suivantes (questions, critères fixés avant la mesure, lots) : [protocoles-experimentaux.md](protocoles-experimentaux.md).

## Phase 0 — Décisions de cadrage

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T01 | Choisir l'architecture générale : modèles indépendants, encodeur partagé + têtes (recommandé), ou généraliste | @toi | S |
| T02 | Choisir la priorité : segmentation d'abord puis TNM (recommandé), tout en parallèle, ou fusion et TNM d'abord | @toi | S |
| T03 | Choisir la forme : modules Python + notebooks, interface graphique, ou recherche reproductible avec MLflow | @toi | S |
| T04 | Donner la mémoire GPU de la machine et l'accès Colab (gratuit, Pro) | fait le 23/12 : Colab payant pour la phase 2 | S |
| T05 | Choisir le niveau d'autonomie du projet (`pm set ia-oncologie autonomy ...`) | @toi | S |

## Phase 1 — Données (semaines 1-2)

État au 22/12/2026 (`phase-1-donnees` fusionnée dans `main`, suite sur `phase-1-suite`) : compte rendu dans
[rapports/phase-1.md](rapports/phase-1.md).

| Id | Tâche | Qui | Taille | État |
|---|---|---|---|---|
| T10 | Lire licences et conditions d'accès de BraTS, MSD, LIDC-IDRI, CAMELYON16, CPTAC ; noter dans `docs/donnees.md` ce qui demande une inscription ou un accord | @ia | M | fait |
| T11 | Obtenir l'accès à BraTS 2021 : compte Synapse + acceptation des conditions + jeton dans `~/.synapseConfig` (recommandé, ~13 Go), ou client IBM Aspera pour la copie TCIA (142 Go) ; voir [donnees.md](donnees.md) | @toi | S | fait le 22/12 : compte, jeton, équipe BraTS 2021 ; données 2021 archivées sur Synapse, reprises dans BraTS 2023 GLI dont l'accord (CC BY-NC, [brats2021-synapse.md](brats2021-synapse.md)) est accepté ; téléchargement autorisé (vérifié) |
| T12 | Créer l'environnement Python (PyTorch, MONAI, TorchIO, SimpleITK, NiBabel) et figer les versions | @ia | S | fait (torch 2.15.0 : MONAI 1.6.2 casse avec 2.16) |
| T13 | Télécharger MSD Liver et MSD Brain (accès libre) dans `data/raw/` | @ia | M | fait le 22/12 : archives téléchargées par Léonard (MD5 vérifiés), extraites et contrôlées par la tâche 3cb9 ; MSD Brain 484 cas annotés + 266 sans label, MSD Liver 131 + 70 |
| T14 | Télécharger BraTS une fois l'accès obtenu | @attente(inscription BraTS) | M | fait le 22/12 : archive BraTS 2023 GLI et table de correspondance téléchargées par Léonard (MD5 vérifiés), extraites et contrôlées par la tâche 3cb9 (1 251 cas, 4 modalités et la segmentation) ; labels réels 1, 2, 3 vérifiés |
| T15 | Télécharger LIDC-IDRI (TCIA) | @ia | M | script fait, 2 séries sur 1 018 ; téléchargement DICOM arrêté par Léonard le 22/12, à relancer par lui (`tools/get_datasets.sh download lidc_dicom`, ~128 Go) |
| T16 | Scripts de conversion DICOM → NIfTI, contrôle d'orientation et d'espacement | @ia | M | fait ; vérifié sur 2 scanners réels ; cas aux masques non placés écartés de l'entraînement (`lidc.excluded_cases`) |
| T17 | Splits 70/15/15 par patient, fixés dans `data/splits/`, avec un test qui refuse un patient présent dans deux splits | @ia | S | fait (MSD Brain, MSD Liver, LIDC) |
| T18 | Statistiques des jeux : volumes, espacements, classes, déséquilibre, taille des tumeurs | @ia | M | outil fait ; LIDC (annotations), MSD Brain et MSD Liver (images) faits le 22/12 ; images LIDC après le téléchargement DICOM |
| T19a | Archives Drive des jeux (skill drive-data-archives, montage d'ECV) : une archive tar par jeu dans `MyDrive/OncoImaging/data/`, `tools/get_datasets.sh`, envoi par rclone (remote `gdrive`) | @ia | M | fait ; msd_brain envoyé le 22/12 à 23:08 (même taille sur le Drive et en local, vérifié) |
| T19b | Gabarit de notebook Colab : clone du dépôt, archive lue depuis le Drive monté puis extraite sur le disque local, reprise d'entraînement (modèle, optimiseur, scheduler, epoch, config), sorties synchronisées vers `MyDrive/OncoImaging/runs/` | @ia | M | fait ; exécuté en local (jeu synthétique, arrêt puis reprise) |
| T19c | Lire les résultats de la tâche 3cb9 (journaux `data/logs/prepare_*.log`), committer `docs/stats/` régénéré, relever les problèmes de géométrie de `conversion.csv`, dater l'envoi Drive dans `data-drive.md` | @ia | S | fait le 23/12 pour MSD (`docs/stats/msd_*.md` committés, envoi Drive daté) ; `conversion.csv` de LIDC attend le téléchargement DICOM (T15) |
| T19d | Essai local du notebook sur un petit échantillon réel (`ONCO_DATASET=msd_brain ONCO_MAX_CASES=4`) | @ia | S | fait le 23/12 : 4 cas par split, 1 epoch sur CPU en 87 s, checkpoint, historique et MLflow écrits |
| T19e | Place sur le Drive (23 Go libres) : MSD Liver (29 Go) et LIDC converti (~50 Go) n'y tiennent pas. Choisir : plus d'espace, version réduite de LIDC pour Colab (rééchantillonnée, recadrée), ou LIDC entraîné ailleurs ; MSD Liver se télécharge directement sur Colab | @toi | S | décidée le 22/12 : LIDC hors Colab pour l'instant (lieu d'entraînement choisi en phase 2), pas d'archive LIDC ; MSD Liver téléchargé directement sur Colab depuis le miroir AWS, sans passer par le Drive |
| T19f | Ouvrir `notebooks/colab_template.ipynb` sur Colab (GPU, `REV = "main"`, `DATASET = "msd_brain"`) : montage du Drive, extraction de msd_brain, arrêt pendant l'entraînement et reprise, `experiments/<RUN>` dans `MyDrive/OncoImaging/runs/` | @toi | S | msd_brain est sur le Drive depuis le 22/12 : à faire ; BraTS ira aussi sur le Drive, envoi sur feu vert (décision du 23/12) |
| T19g | Correspondance des sujets MSD Brain ↔ BraTS 2021 (mêmes patients 2016-2017) par comparaison des volumes, puis split BraTS par patient aligné sur `data/splits/msd_brain.csv` et vérifié par `splits.check_disjoint` dans un test ; labels BraTS 2023 1 nécrose, 2 œdème, 3 rehaussement (le 4 de 2021 devient 3, vérifié) ; la table BraTS2023_2017_GLI_Mapping.xlsx donne l'identifiant BraTS 2017 de 285 cas | @ia | M | fait le 23/12 (lot L2, [correspondance-msd-brats.md](correspondance-msd-brats.md)) : 262 cas BraTS sont le même examen qu'un cas MSD (tous parmi les 285 à identifiant 2017), aucun au centre 18 ; split `data/splits/brats2021.csv` : 608 / 131 / 130 patients, centre 18 (382 cas, 264 patients) en `test_externe`, 262 patients alignés sur MSD, seconds examens avec le premier ; 59 sujets MSD sont déjà sur plusieurs ensembles de `msd_brain.csv` (fuite interne à MSD, laissée telle quelle par décision du 23/12 ; les chiffres sur MSD Brain seul ne servent pas de résultat) |
| T19 | Relire le pipeline de données, les splits et le montage Drive/Colab | @toi | S | relecture par l'agent faite le 22/12 (7 corrections, [rapport](rapports/phase-1.md)) ; pull request [#1](https://github.com/lrivals/onco-imaging/pull/1) fusionnée par Léonard le 22/12 ; fait |

Livrable : pipeline de données reproductible.

## Phase 2 — Segmentation et détection (semaines 3-5)

Lots L1, L3 et L4 de [protocoles-experimentaux.md](protocoles-experimentaux.md) faits le 23/12 (branche
`phase-2-l1-l3-l4`) : chargeur BraTS 4 canaux (`onco.data.brats`), évaluation (`onco.eval`, `scripts/evaluate.py`),
`configs/brats_unet.yaml` et inférence de test (`onco.training.infer`). BraTS compte 1 251 cas pour 1 133 patients
(118 seconds examens `-001`) : le split de L2 (T19g) les garde avec leur patient. L2 fait le 23/12 (branche
`phase-2-l2`) : correspondance MSD Brain ↔ BraTS et split BraTS, voir
[correspondance-msd-brats.md](correspondance-msd-brats.md).
Code de L7 (nnU-Net : `onco.nnunet`, `scripts/nnunet_brats.py`, `notebooks/colab_nnunet.ipynb`) et de L9 (FROC
LIDC : `onco.froc`, `scripts/evaluate_lidc.py`) fusionné le 23/12, vérifié sur des cas synthétiques seulement.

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
| T60 | Rédiger les fiches des articles déjà ingérés (65 au 22/12, toutes faites selon `paperdb status` ; 8 articles arXiv en cours d'ajout) | fait | M |
| T61 | Télécharger les 29 articles hors arXiv listés dans [bibliographie.md](bibliographie.md#à-télécharger-à-la-main) et les déposer dans `inbox/` avec leur .ris | @toi | M |
| T61b | Ingérer les PDF déposés et leur donner leurs axes | @ia | S |
| T62 | Articles de référence des jeux : MSD et BraTS 2021 ingérés ; BRATS 2015, LIDC-IDRI, CAMELYON16 et Duke dans T61 | fait | S |
| T63 | Relever dans `benchmarks.csv` les Dice publiés sur BraTS et MSD, pour situer nos baselines | @ia | M |
