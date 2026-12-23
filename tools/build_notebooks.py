"""Génère notebooks/colab_template.ipynb (T19b). Modifier ce fichier, pas le notebook :

    .venv/bin/python tools/build_notebooks.py

Les tests de tests/test_training.py vérifient que le notebook est à jour et l'exécutent en
local deux fois sur le jeu synthétique (arrêt après une epoch, puis reprise).
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "colab_template.ipynb"

INTRO = """# Gabarit d'entraînement : PC ou Colab, avec reprise

Prototype de recherche, **pas un outil de diagnostic**.

Ce notebook relie les briques de la phase 1 :

1. **Préparation** : sur Colab, clone du dépôt (`REV`), installation, Drive monté, sorties précédentes
   restaurées depuis `MyDrive/OncoImaging/runs/`, jeu extrait sur le disque local depuis
   `MyDrive/OncoImaging/data/<jeu>.tar` (ou téléchargé directement pour MSD). En local : rien
   n'est téléchargé ; un jeu absent est pris sur le Drive par rclone, sinon la cellule s'arrête avec
   la commande à lancer.
2. **Configuration** : `configs/train_template.yaml`, remplacée par les paramètres ci-dessous.
3. **Entraînement** : 3D U-Net MONAI, checkpoint à chaque epoch (modèle, optimiseur, scheduler, epoch,
   config, run MLflow), durée et mémoire maximale de chaque epoch dans MLflow ; sur Colab,
   `experiments/<RUN>/` est copié sur le Drive toutes les 10 min et à la fin. Relancer le notebook avec
   le même `RUN` reprend après la dernière epoch terminée.
4. **Test** : fenêtre glissante sur `test` et `test_externe` (s'il existe), évaluation par `onco.eval`
   (Dice, HD95, lésions, calibration, intervalles à 95 %) dans `experiments/<RUN>/eval/<split>/`. Une
   session coupée reprend au premier cas non évalué. Pas de test tant que l'entraînement n'est pas fini.

Paramètres (variables d'environnement `ONCO_*` ou valeurs ci-dessous) :

| Paramètre | Défaut | Rôle |
|---|---|---|
| `CONFIG` | `train_template` | fichier `configs/<CONFIG>.yaml` (P1 : `brats_unet`) |
| `DATASET` | celui de la config | `synthetic`, `msd_brain`, `msd_liver`, `lidc`, `brats2021` |
| `SEED` | celle de la config | graine ; donnée, elle s'ajoute au nom du run (`brats-unet-s0`) |
| `RUN` | celui de la config | nom du run : dossier `experiments/<RUN>/` |
| `EPOCHS` | celui de la config | nombre total d'epochs |
| `STOP_AFTER` | aucun | arrêter après n epochs dans cette session (essai de reprise) |
| `MAX_CASES` | aucun | limiter le nombre de cas par split (petit échantillon) |
| `OVERRIDES` | aucun | JSON fusionné dans la config, ex. `{"data": {"patch": [64, 64, 64]}}` (essai CPU) |
| `SPLIT_FILE` | aucun | split provisoire (csv), à la place de `data/splits/<jeu>.csv` (essai avant le split fixé) |
| `REV` | `main` | branche ou commit cloné sur Colab |

Sur Colab : Exécution > Modifier le type d'exécution > GPU, puis tout exécuter. Si la cellule de
préparation met à jour des paquets déjà importés, redémarrer la session et relancer."""

SETUP = '''# Préparation : PC (local) ou Colab
import os
import subprocess
import sys
from pathlib import Path

CONFIG = os.environ.get("ONCO_CONFIG", "train_template")
DATASET = os.environ.get("ONCO_DATASET")            # None : celui de la config
SEED = int(os.environ["ONCO_SEED"]) if os.environ.get("ONCO_SEED") else None
RUN = os.environ.get("ONCO_RUN")                    # None : celui de la config (+ -s<SEED>)
EPOCHS = int(os.environ["ONCO_EPOCHS"]) if os.environ.get("ONCO_EPOCHS") else None
STOP_AFTER = int(os.environ["ONCO_STOP_AFTER"]) if os.environ.get("ONCO_STOP_AFTER") else None
MAX_CASES = int(os.environ["ONCO_MAX_CASES"]) if os.environ.get("ONCO_MAX_CASES") else None
SPLIT_FILE = os.environ.get("ONCO_SPLIT_FILE") or None
OVERRIDES = os.environ.get("ONCO_OVERRIDES") or None  # JSON fusionné dans la config
REV = os.environ.get("ONCO_REV", "main")
DRIVE_DIR = "/content/drive/MyDrive/OncoImaging"   # data/*.tar et runs/ ; None : pas de Drive
REPO_URL = "https://github.com/lrivals/onco-imaging.git"
COLAB = "google.colab" in sys.modules

if COLAB:
    ROOT = Path("/content/onco-imaging")
    if not ROOT.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(ROOT)], check=True)
    subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin"], check=True)
    # Branche : sa dernière version sur GitHub (même après un push en cours de session) ; sinon commit.
    remote_ref = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "-q", "--verify", f"origin/{REV}"],
                                capture_output=True).returncode == 0
    subprocess.run(["git", "-C", str(ROOT), "checkout", "-q", f"origin/{REV}" if remote_ref else REV],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)
    # MONAI 1.6.2 ne s'importe pas avec torch 2.16 : revenir à la 2.15 si besoin.
    if subprocess.run([sys.executable, "-c", "import monai"], capture_output=True).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch==2.15.0"], check=True)
        print("torch remplacé par la 2.15.0 : redémarrer la session puis relancer le notebook")
else:
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / ".git").exists())
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from onco import drive_data  # noqa: E402
from onco.paths import load_config  # noqa: E402

config = load_config(CONFIG)
DATASET = DATASET or config["dataset"]
RUN = RUN or config["run"] + (f"-s{SEED}" if SEED is not None else "")

OUT = f"experiments/{RUN}"
if COLAB and DRIVE_DIR:
    drive_data.mount_drive()
    drive_data.restore_outputs(OUT, drive_dir=DRIVE_DIR)
    if DATASET != "synthetic":
        drive_data.prepare_data(DATASET, drive_dir=DRIVE_DIR)
elif DATASET != "synthetic":  # local : archive du Drive par rclone, jamais de téléchargement implicite
    drive_data.prepare_data(DATASET, drive_dir=None, download=False)
print(f"ROOT={ROOT}  CONFIG={CONFIG}  DATASET={DATASET}  RUN={RUN}  COLAB={COLAB}")'''

CONFIG = '''# Configuration : configs/<CONFIG>.yaml + paramètres
from onco.training.loop import dataset_files

import json


def merge(base, extra):
    for k, v in extra.items():
        base[k] = merge(base.get(k, {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


merge(config, json.loads(OVERRIDES) if OVERRIDES else {})
config.update(dataset=DATASET, run=RUN, stop_after=STOP_AFTER)
if EPOCHS:
    config["train"]["epochs"] = EPOCHS
if SEED is not None:
    config["train"]["seed"] = SEED
config["data"]["max_cases"] = MAX_CASES
if SPLIT_FILE:
    config["data"]["split_file"] = SPLIT_FILE
files, info = dataset_files(config)
print({split: len(cases) for split, cases in files.items()}, info)'''

TRAIN = '''# Entraînement (reprend après la dernière epoch terminée si experiments/<RUN>/ a un checkpoint)
from onco.training.loop import run

with drive_data.PeriodicSync(OUT, DRIVE_DIR if COLAB else None):
    summary = run(config, out_dir=ROOT / OUT)
print({k: v for k, v in summary.items() if k != "history"})'''

INFER = '''# Test : fenêtre glissante sur test et test_externe, évaluation (onco.eval), seulement en fin d'entraînement
from onco.training.infer import infer

if summary["epochs_done"] < config["train"]["epochs"]:
    print("entraînement pas fini : test sauté (relancer avec le même RUN)")
    tests = {}
else:
    with drive_data.PeriodicSync(OUT, DRIVE_DIR if COLAB else None):
        tests = infer(config, out_dir=ROOT / OUT)
tests'''

RESULTS = '''# Historique et suivi MLflow
import mlflow
import pandas as pd

mlflow.set_tracking_uri(f"sqlite:///{ROOT / OUT / 'mlflow.db'}")
runs = mlflow.search_runs(experiment_names=[DATASET])
print(runs[["run_id", "tags.mlflow.runName", "status"]].to_string(index=False))
pd.DataFrame(summary["history"])'''


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata.update({
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    })
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(SETUP), nbf.v4.new_code_cell(CONFIG),
                nbf.v4.new_code_cell(TRAIN), nbf.v4.new_code_cell(INFER), nbf.v4.new_code_cell(RESULTS)]
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i}"
    return nb


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(), OUT)
    print(f"écrit : {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
