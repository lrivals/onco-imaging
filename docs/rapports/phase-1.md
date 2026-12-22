# Phase 1 — Données : compte rendu

22/12/2026, mis à jour le 23/12. Branche `phase-1-donnees` fusionnée dans `main` le 22/12
([#1](https://github.com/lrivals/onco-imaging/pull/1)) ; la suite de la phase passe par la branche
`phase-1-suite`. Tâches T10 à T19e ; relecture de la branche faite (voir « Relecture »). Tout ce qui est écrit « vérifié » a été lancé et observé ; le reste est dit en attente.

## En bref

- Le code de la chaîne de données est écrit et testé : environnement figé, téléchargements (MSD, LIDC),
  conversion DICOM → NIfTI RAS avec contrôle de géométrie, splits par patient, statistiques, archives
  Drive, gabarit de notebook Colab avec reprise. **53 tests passent** (`.venv/bin/python -m pytest`,
  données synthétiques, ~1 min), dont 7 ajoutés par la relecture.
- Les splits des trois jeux sont **fixés et versionnés** (`data/splits/`), alors qu'aucun jeu n'est encore
  complet en local : les listes de cas viennent de `dataset.json` (lu en tête des tars MSD) et de la base
  d'annotations pylidc (LIDC).
- **Données en local le 22/12 au soir** : Léonard a téléchargé lui-même les archives BraTS 2023 GLI,
  la table de correspondance BraTS 2023 ↔ 2017, MSD Brain et MSD Liver (MD5 vérifiés). La tâche 3cb9
  (22:53 à 23:40) les a extraites et contrôlées : **BraTS 1 251 cas, MSD Brain 484 cas annotés,
  MSD Liver 131**, splits inchangés, statistiques MSD écrites, msd_brain envoyé sur le Drive.
- BraTS : labels réels 1 nécrose, 2 œdème, 3 rehaussement (le 4 de BraTS 2021 est renuméroté 3).
- **Essai réel du notebook (T19d) fait le 23/12** : MSD Brain, 4 cas par split, 1 epoch sur CPU en 87 s.
- LIDC : seules 2 séries DICOM sur 1 018 sont là ; Léonard a arrêté les téléchargements le 22/12,
  la suite est à relancer par lui.
- Décisions du 22/12 : BraTS 2021 par Synapse ; LIDC hors Colab pour l'instant ; MSD Liver téléchargé
  directement sur Colab (T19e).
- Attend Léonard : la session Colab (T19f).

## Jeux de données

| Jeu | Licence, accès | En local | Sur le Drive | Split |
|---|---|---|---|---|
| MSD Task01 BrainTumour | CC BY-SA 4.0, libre | oui, 22/12 (484 cas annotés + 266 sans label) | oui, 22/12 à 23:08 (7,6 Go, taille vérifiée) | fixé : 484 patients |
| MSD Task03 Liver | CC BY-SA 4.0, libre | oui, 22/12 (131 cas annotés + 70 sans label) | jamais (T19e) : Colab le télécharge directement du miroir AWS | fixé : 131 patients |
| LIDC-IDRI | CC BY 3.0, libre | 2 séries sur 1 018 (essai) ; téléchargement arrêté par Léonard le 22/12 | non (T19e) : LIDC reste hors Colab, lieu d'entraînement choisi en phase 2 | fixé : 1 010 patients, 1 018 scans |
| BraTS 2021 | Synapse (voie retenue) : non commercial, remerciement et citations imposés | oui, 22/12 (copie BraTS 2023 GLI, 1 251 cas, 13,2 Go) | non (14 Go libres sur le Drive) | — (T19g) |
| CAMELYON16, CPTAC, Duke | CC0 ; CC BY 4.0 ; CC BY-NC 4.0 | non (phases 4, priorité basse) | — | — |

Détail des licences, citations et pièges : [docs/donnees.md](../donnees.md). Deux pièges à retenir :

- **MSD Brain reprend des patients de BraTS 2016-2017**, donc présents dans BraTS 2021 : ne pas entraîner
  sur l'un et tester sur l'autre sans table de correspondance (T19g). Ses labels (1 œdème, 2 non rehaussé,
  3 rehaussé) ne sont pas ceux de BraTS (1 nécrose, 2 œdème, 4 rehaussé en 2021, 3 dans la copie
  BraTS 2023 utilisée ici).
- **LIDC : 8 patients ont deux scanners** ; le découpage les garde ensemble.

## Splits (T17)

70/15/15 **par patient**, graine 20261222, par plus forts restes. Les patients sont attribués dans un
ordre tiré de la liste triée : relancer donne le même split. `scripts/make_splits.py` refuse de réécrire un
split fixé, et s'arrête si la liste des cas a changé (empreinte dans le `.json`).

| Jeu | Train | Val | Test | Strates |
|---|---|---|---|---|
| msd_brain | 339 | 73 | 72 | — |
| msd_liver | 92 | 20 | 19 | — |
| lidc (patients) | 708 (711 scans) | 151 (155) | 151 (152) | avec nodule : 613 / 131 / 131 ; sans : 95 / 20 / 20 |

Contrôles : `check_no_leak` lève une erreur si un patient a des cas dans deux splits ; le test
`test_fixed_splits_have_no_leak` le lance sur chaque fichier de `data/splits/` et vérifie les proportions.
Le test `test_check_no_leak_refuses_patient_in_two_splits` construit une fuite et vérifie qu'elle est
refusée. Les cas `imagesTs` de MSD (sans label publié) restent hors split.

## Volumes et statistiques (T18)

LIDC-IDRI, d'après la base pylidc ([docs/stats/lidc.md](../stats/lidc.md), par split) :

- 1 018 scans ; épaisseur de coupe médiane 2 mm (0,6 à 5) ; pixel 0,70 mm (0,46 à 0,98) ; 204 coupes en
  médiane (65 à 764) ; produit de contraste dans 31 % des scans.
- 2 651 nodules annotés (≥ 3 mm), 2 par scan en médiane (0 à 23) ; 135 scans sans nodule.
- Diamètre médian 7,8 mm [6,1 ; 11,1], volume médian 120 mm³ ; malignité médiane ≥ 4 pour 377 nodules,
  ≤ 2 pour 875, 3 (indéterminé) pour 956.
- Accord entre lecteurs : 34 % des nodules tracés par les 4 radiologues, **29 % par un seul**. 14 groupes
  ont plus de 4 annotations, donc des nodules voisins fusionnés par le regroupement de pylidc.
- Déséquilibre (2 scanners convertis) : un voxel de nodule pour environ 5 500 voxels.
- HU minimales à −2 048 et −3 024 : remplissage hors du champ de vue, à écrêter (fenêtre du gabarit :
  −1 000 à 400 HU).

MSD Brain et MSD Liver (images réelles, 23/12) : [docs/stats/msd_brain.md](../stats/msd_brain.md),
[docs/stats/msd_liver.md](../stats/msd_liver.md), par split.

- MSD Brain : 240 × 240 × 155 à 1 mm et RAS pour les 484 cas. Tumeur entière (WT) médiane 94 mL,
  1 voxel sur 95 ; tumeur rehaussée (ET) 1 voxel sur 582, **absente dans 12 cas**.
- MSD Liver : 512 × 512, 74 à 987 coupes, coupes de 0,7 à 5 mm (médiane 1), tout en RAS. Foie et
  tumeur médiane 1,6 L ; **tumeur absente dans 13 cas sur 131**, 1 voxel sur 4 345 en médiane. HU
  jusqu'à −2 048 hors champ de vue, à écrêter comme pour LIDC.
- Le reste de LIDC (images) attend le téléchargement DICOM.

## Conversion DICOM → NIfTI (T16)

- `series_geometry` signale coupes manquantes, positions dupliquées, espacement irrégulier, statif incliné
  et orientation non orthonormée. Chaque cas est testé sur une série DICOM synthétique.
- Sortie orientée RAS (vérifié avec nibabel), CT en HU int16, masques de consensus (≥ 50 % des lecteurs)
  et masques d'instances (un numéro par nodule) sur la même grille.
- **Vérifié sur 2 scanners réels** (LIDC-IDRI-0001 et 0002) : les centres des masques tombent à 1-2 mm de
  ceux de pylidc en coordonnées monde. Le masque de 0001 porte une HU médiane de 24 (nodule solide) ; le
  masque transposé tombe dans le poumon (−861 HU), donc les axes ne sont pas inversés.

## Drive et Colab (T19a, T19b)

- Montage du skill drive-data-archives : `tools/get_datasets.sh` (check, download, pack, unpack, push,
  pull), `onco.drive_data` (prepare_data, PeriodicSync, restore_outputs), `make harvest`. Ajouté au
  montage : téléchargement direct MSD avec contrôle MD5 et du nombre de cas, refus d'un envoi qui
  dépasse 90 % de la place libre. Doc : [docs/data-drive.md](../data-drive.md).
- **Testé** : aller-retour pack/unpack, liens suivis, `prepare_data` par un Drive simulé (tests). Accès
  rclone réel : dossiers `OncoImaging/data` et `OncoImaging/runs` créés, `README.txt` déposé (dossier
  privé, non partagé), place libre lue (24,8 Go).
- **Envoi réel vérifié** : `msd_brain.tar` (7 608 227 840 octets) envoyé le 22/12 à 23:08, même taille
  sur le Drive et dans `data_archives/`. **Pas encore testé** : tout ce qui se passe sur Colab (T19f).
- Décision T19e (22/12) : pas d'archive LIDC sur le Drive ; MSD Liver ne passe pas par le Drive, Colab
  le télécharge depuis le miroir AWS (`prepare_data`, MD5 vérifié).
- Gabarit `notebooks/colab_template.ipynb`, généré par `tools/build_notebooks.py`. Il clone le dépôt,
  monte le Drive, restaure les sorties et extrait le jeu sur le disque local. Il entraîne un 3D U-Net MONAI
  avec un checkpoint par epoch : modèle, optimiseur, scheduler, GradScaler, epoch, config, générateurs
  aléatoires, identifiant MLflow. Les sorties sont copiées sur le Drive toutes les 10 min.
- **Exécuté en local** sur le jeu synthétique : arrêt après 1 epoch, puis relance qui reprend à
  l'epoch 2 avec le même run MLflow (test `test_notebook_runs_locally_and_resumes`). Une config modifiée
  (hors nombre d'epochs) est refusée à la reprise. **Essai réel (T19d, 23/12)** : `ONCO_DATASET=msd_brain ONCO_MAX_CASES=4
  ONCO_EPOCHS=1`, notebook exécuté en local de bout en bout en 87 s sur CPU (3 fils) : 4 cas par split,
  4 canaux et 4 classes lus, checkpoint, `history.csv`, `summary.json` et run MLflow écrits. Le Dice
  de validation (0,011 après 1 epoch sur 4 cas) ne mesure rien, seule la chaîne est vérifiée.

## Téléchargements (22/12)

La tâche b339 (téléchargements par le réseau, partie à 15:12) a été arrêtée le soir à la demande de
Léonard, avec les tâches qu'elle remplaçait. **Léonard a téléchargé les archives lui-même** ; leurs MD5 ont été vérifiés (MSD : sommes de MONAI ; BraTS : sommes de Synapse) avant de
les placer dans `data/downloads/`. La tâche **3cb9** (22:53 à 23:40, terminée sans erreur) a ensuite
repris les mêmes chaînes, qui ont reconnu les archives déjà là au lieu de les retélécharger :

| Étape | Résultat | Journal |
|---|---|---|
| BraTS (en parallèle) | « déjà téléchargé, MD5 correct » pour le zip et la table ; 1 251 cas, 4 modalités et la segmentation ; témoin écrit | `data/logs/download_brats2021.log` |
| MSD Brain | 484 + 266 cas ; split inchangé ; statistiques ; envoi Drive vérifié (23:08) | `data/logs/prepare_msd_brain.log` |
| MSD Liver | 131 + 70 cas ; split inchangé ; statistiques (pas d'envoi Drive, décision T19e) | `data/logs/prepare_msd_liver.log` |

`tools/get_datasets.sh check` le 23/12 : msd_brain, msd_liver et brats2021 prêts ; lidc_dicom et
lidc absents. Le téléchargement BraTS par Synapse reprend désormais un fichier interrompu au lieu de
repartir de zéro ; le fichier partiel de la première tentative (10,5 Go) a été supprimé à la demande
de Léonard. Les archives complètes restent dans `data/downloads/` (~50 Go, hors git).

## Choix faits en route (à relire)

- `data/splits/` est suivi par git (exception dans `.gitignore`). Il ne contient que des identifiants de
  cas publics, et les splits doivent être fixes et visibles sur Colab.
- PyTorch figé en 2.15.0 : MONAI 1.6.2 ne s'importe pas avec torch 2.16. Le notebook revient à la 2.15
  sur Colab si besoin.
- pylidc 0.2.3 utilise des alias numpy retirés : ils sont fournis à ses seuls modules, sans toucher au
  numpy global.
- LIDC : identifiant de cas = patient + empreinte de la série (`LIDC-IDRI-0001_718b6593`). Strate du
  split = présence d'au moins un nodule annoté.
- Pas de fichier LICENSE dans le dépôt : le champ licence est absent de `pyproject.toml`.

## BraTS 2021 (T11, T14, T19g)

- Voie Synapse retenue le 22/12. Compte, jeton et adhésion à l'équipe « BraTS 2021 Participants
  Staging » faits le 22/12. Le dossier de données 2021 reste fermé : **la page BraTS 2021 est
  archivée**, la cohorte est reprise dans BraTS 2023 GLI (syn51156910), sous un autre accord
  (CC BY-NC 4.0, remerciement propre à BraTS 2023, nom d'utilisateur partagé avec les organisateurs).
  Textes : [docs/brats2021-synapse.md](../brats2021-synapse.md). BraTS 2023 fournit aussi la table de
  correspondance avec BraTS 2017, utile à T19g.
- `tools/get_datasets.sh download brats2021` est écrit : `scripts/download_brats.py` télécharge
  l'archive d'entraînement BraTS 2023 GLI et la table de correspondance (noms vérifiés dans le
  dossier), avec contrôle MD5, puis chaque cas est vérifié (4 modalités et la segmentation, 1 251 cas)
  avant le témoin. Testé sur de fausses archives (zip 2023 et tar 2021 ; complète, cas manquant,
  modalité manquante). Rangement vu sur les vraies données :
  `ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/BraTS-GLI-xxxxx-000/` (détail dans
  [docs/donnees.md](../donnees.md)). synapseclient 4.15.0 est figé ; il a fait passer `Deprecated` en 1.3.1
  (seul torchio s'en sert, il accepte ≥ 1.2) et setuptools en 80.10.2 (la dernière qui garde
  `pkg_resources`, dont pylidc a besoin).
- Données vérifiées le 23/12 : 3 segmentations lues avec nibabel ont les valeurs 0, 1, 2, 3
  (240 × 240 × 155, 1 mm). Les labels sont donc contigus, mais **leur sens diffère de MSD Brain**
  (BraTS 1 nécrose, 2 œdème, 3 rehaussé ; MSD 1 œdème, 2 non rehaussé, 3 rehaussé) : à renuméroter
  pour combiner les deux jeux. La table de correspondance donne l'identifiant BraTS 2017 de 285 cas.
- T19g (correspondance MSD Brain ↔ BraTS, puis split BraTS par patient aligné sur
  `data/splits/msd_brain.csv`, vérifié par `splits.check_disjoint`) peut commencer : les données sont là.

## Relecture de la branche (T19)

`git diff main...phase-1-donnees` relu en entier : un commit par correction, chacune avec un test qui
échouait avant.

| Défaut | Effet | Correction |
|---|---|---|
| `get_datasets.sh` : fonctions appelées sous `cmd \|\| status=1`, donc sans `set -e` | un MD5 faux ou un contrôle du nombre de cas en échec écrivait quand même le témoin `.complete` (vérifié : code 0 et témoin écrit) ; `pack` renommait un tar incomplet | `\|\| return 1` à chaque étape ; tests avec un faux tar servi en local |
| LIDC, masques non placés | le scanner était écrit avec des labels vides et compté comme converti : il serait entré dans l'entraînement comme un scanner sans nodule | `lidc.excluded_cases` (lit `conversion.csv`) ; entraînement et statistiques les écartent |
| LIDC, volume en z décroissant | tolérance de correspondance négative : tous les masques refusés (« écart 0.00 mm ») | valeur absolue |
| Reprise avec plus d'epochs | le cosinus gardait l'ancien terme : le taux remontait à 0,001 | terme et taux recalés sur le nouveau total |
| `patient_id` vide dans un split | lu comme `""`, accepté comme un patient commun | refusé par `check_no_leak` |
| Labels non contigus (BraTS) | erreur obscure de one-hot dans MONAI | refus avec la marche à suivre |
| Notebook relancé dans la même session Colab | un correctif poussé entre-temps n'était pas pris | extraction depuis `origin/<REV>` |

Vérifié aussi, sans défaut trouvé : découpage par patient et empreinte des splits, contrôle de
géométrie DICOM, ordre des coupes lu par SimpleITK, reprise des téléchargements LIDC, checkpoint
atomique. Hygiène du dépôt public : aucune donnée d'image, aucun jeton, aucun chemin personnel dans
les fichiers suivis ; `CLAUDE.local.md` et `docs/.mission-plan.md` restent hors de git.

## Ce qui attend Léonard

1. **T19f — session Colab** : ouvrir
   <https://colab.research.google.com/github/lrivals/onco-imaging/blob/main/notebooks/colab_template.ipynb>
   avec un GPU, garder `REV = "main"` et mettre `DATASET = "msd_brain"` dans la cellule de
   préparation, tout exécuter, interrompre pendant l'entraînement, relancer, et vérifier que
   l'entraînement reprend après la dernière epoch et que `experiments/<RUN>` apparaît dans
   `MyDrive/OncoImaging/runs/`. L'archive msd_brain est sur le Drive depuis le 22/12 à 23:08.
2. **LIDC DICOM (T15)** : relancer le téléchargement quand la ligne le permet
   (`tools/get_datasets.sh download lidc_dicom`, ~128 Go, reprend où il s'est arrêté), puis
   `scripts/prepare_dataset.sh lidc`.
3. Choisir une licence pour le dépôt public (aucune aujourd'hui).
