# IA oncologie — imagerie médicale

Prototype de recherche en deep learning : détecter, localiser et segmenter des tumeurs sur des images médicales
(IRM, scanner, histopathologie), puis caractériser les lésions et, quand les données le permettent, estimer le
stade (TNM, stades I à IV).

**Ce n'est pas un outil de diagnostic.** Le prototype ne sert ni à poser un diagnostic ni à décider d'un traitement.
Toute utilisation clinique demanderait une validation prospective, une étude des biais et un cadre réglementaire.

## Démarche

1. Modèles spécialisés par cancer et par modalité, mesurés sur des benchmarks publics (segmentation d'abord).
2. Encodeur partagé avec adaptateurs par modalité et têtes spécialisées (généralisation entre cancers).
3. Fusion multimodale (images d'un même patient, données cliniques).
4. Stadification TNM propre à chaque cancer, avec la réponse « données insuffisantes » quand il manque une
   information.

Premier sous-projet : **BraTS + MONAI + 3D U-Net**, comparé à nnU-Net, puis transfert vers un jeu CT
(MSD Liver).

## Fichiers

- [docs/cadrage.md](docs/cadrage.md) : architecture, jeux de données, phases, expériences E1 à E8, métriques,
  décisions à prendre.
- [docs/taches.md](docs/taches.md) : plan de travail et toutes les tâches, par phase (T01 à T63).
- [docs/bibliographie.md](docs/bibliographie.md) : lectures, rangées par thème ; elles alimentent la base d'articles.
- [docs/donnees.md](docs/donnees.md) : licences, accès et pièges de chaque jeu de données.
- [docs/data-drive.md](docs/data-drive.md) : archives des jeux sur Google Drive, accès depuis Colab, sorties.
- [docs/stats/](docs/stats/) : statistiques des jeux (géométrie, classes, lésions) par split.
- [notebooks/colab_template.ipynb](notebooks/colab_template.ipynb) : gabarit d'entraînement PC/Colab avec reprise.

## Démarrage

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest                     # tests (données synthétiques, sans téléchargement)
tools/get_datasets.sh check                    # état des jeux de données
tools/get_datasets.sh download msd_brain       # téléchargement direct (long : plusieurs Go)
.venv/bin/python scripts/make_splits.py msd_brain   # vérifie la liste des cas contre le split fixé
.venv/bin/python scripts/dataset_stats.py msd_brain
```

Code : `src/onco/` (données : `data/`, entraînement : `training/`, Drive : `drive_data.py`), scripts dans
`scripts/` et `tools/`, configurations dans `configs/`. Les splits par patient sont fixés dans
`data/splits/` (seul sous-dossier de `data/` suivi par git).
- Base d'articles paperdb : `oncologie` (`~/Documents/Perso/PaperDatabase/bases/oncologie`).

## Règles

- Découpage entraînement / validation / test **par patient**, jamais par image ou par coupe.
- Les données (`data/`), les poids (`checkpoints/`) et les sorties d'expériences (`experiments/`) restent hors de git.
- Les licences des jeux de données se lisent avant le téléchargement ; certaines collections TCIA exigent un accord
  d'utilisation.
- Les calculs lourds passent par une file de calcul locale, ou par Colab avec reprise possible
  (modèle, optimiseur, scheduler, epoch et configuration sauvegardés).
