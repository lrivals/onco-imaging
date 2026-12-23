"""Génère notebooks/colab_template.ipynb (T19b) et notebooks/colab_nnunet.ipynb (L7, P3). Modifier ce
fichier, pas les notebooks :

    .venv/bin/python tools/build_notebooks.py

Les tests de tests/test_training.py vérifient que le gabarit est à jour et l'exécutent en
local deux fois sur le jeu synthétique (arrêt après une epoch, puis reprise) ; tests/test_nnunet.py
vérifie que le notebook nnU-Net est à jour.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "colab_template.ipynb"
OUT_NNUNET = ROOT / "notebooks" / "colab_nnunet.ipynb"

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


NN_INTRO = """# nnU-Net v2 sur BraTS (P3) : PC ou Colab, avec reprise

Prototype de recherche, **pas un outil de diagnostic**.

Protocole P3 (docs/protocoles-experimentaux.md) : nnU-Net 3d_fullres sur le split de P1, comparé au 3D U-Net
MONAI par le même code d'évaluation.

1. **Préparation** : sur Colab, clone du dépôt (`REV`), installation des versions figées
   (`requirements-nnunet.txt` : nnunetv2 2.9.2, torch 2.15.0), Drive monté, sorties précédentes restaurées
   depuis `MyDrive/OncoImaging/runs/`, BraTS extrait sur le disque local par `drive_data.prepare_data`. En local :
   rien n'est téléchargé ni installé.
2. **Conversion et plan** : `onco.nnunet.convert` écrit `Dataset501_BraTS2021` (train + val du split dans
   `imagesTr`, `test` et `test_externe` à part, liens symboliques), puis `nnUNetv2_plan_and_preprocess -c 3d_fullres`
   et `splits_final.json` (un seul pli : train contre val). Le prétraitement est sur le disque local : il est
   refait à chaque session, sauf s'il est complet.
3. **Entraînement** : `nnUNetv2_train 501 3d_fullres 0` dans `experiments/<RUN>/nnUNet_results/`, copié sur le
   Drive toutes les 10 min et à la fin. Relancer avec le même `RUN` reprend (`--c`) au dernier checkpoint de
   nnU-Net (toutes les 50 epochs, et à l'arrêt propre).
4. **Test** : `nnUNetv2_predict` (checkpoint final) sur `test` et `test_externe`, puis `scripts/evaluate.py run`
   dans `experiments/<RUN>/eval/<split>/`, et `scripts/evaluate.py compare` contre le `per_case.csv` de P1.

Paramètres (variables d'environnement `ONCO_*` ou valeurs ci-dessous) :

| Paramètre | Défaut | Rôle |
|---|---|---|
| `SEED` | `0` | répétition 0, 1 ou 2, dans le nom du run (`nnunet-brats-s0`). nnU-Net n'expose pas de graine : les répétitions diffèrent par son aléa non fixé, pas par une graine choisie |
| `EPOCHS` | aucun | variante courte annoncée avant la mesure : trainer existant `nnUNetTrainer_<n>epochs` (1, 2, 5, 10, 20, 50, 100, 250, 500, 750 ; défaut nnU-Net : 1000) ; ajoute `-e<n>` au nom du run |
| `RUN` | `nnunet-brats[-e<n>]-s<SEED>` | dossier `experiments/<RUN>/` |
| `NPROC` | `4` | processus du prétraitement (`-np`) |
| `P1_RUN` | `brats-unet-s<SEED>` | run MONAI de P1 à comparer (`experiments/<P1_RUN>/eval/<split>/per_case.csv`) |
| `REV` | `main` | branche ou commit cloné sur Colab |

Sur Colab : Exécution > Modifier le type d'exécution > GPU, puis tout exécuter. Si l'installation remplace des
paquets déjà importés (torch), redémarrer la session et relancer."""

NN_SETUP = '''# Préparation : PC (local) ou Colab
import os
import subprocess
import sys
from pathlib import Path

SEED = int(os.environ.get("ONCO_SEED", "0"))
EPOCHS = int(os.environ["ONCO_EPOCHS"]) if os.environ.get("ONCO_EPOCHS") else None
RUN = os.environ.get("ONCO_RUN") or f"nnunet-brats{f'-e{EPOCHS}' if EPOCHS else ''}-s{SEED}"
NPROC = int(os.environ.get("ONCO_NPROC", "4"))
P1_RUN = os.environ.get("ONCO_P1_RUN", f"brats-unet-s{SEED}")
REV = os.environ.get("ONCO_REV", "main")
DRIVE_DIR = "/content/drive/MyDrive/OncoImaging"   # data/*.tar et runs/ ; None : pas de Drive
REPO_URL = "https://github.com/lrivals/onco-imaging.git"
COLAB = "google.colab" in sys.modules

if COLAB:
    ROOT = Path("/content/onco-imaging")
    if not ROOT.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(ROOT)], check=True)
    subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin"], check=True)
    remote_ref = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "-q", "--verify", f"origin/{REV}"],
                                capture_output=True).returncode == 0
    subprocess.run(["git", "-C", str(ROOT), "checkout", "-q", f"origin/{REV}" if remote_ref else REV],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT),
                    "-r", str(ROOT / "requirements-nnunet.txt")], check=True)
else:
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / ".git").exists())
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from onco import drive_data, nnunet  # noqa: E402
from onco.paths import SPLITS_DIR, data_dir, load_config  # noqa: E402

OUT = f"experiments/{RUN}"
TRAINER = nnunet.trainer_name(EPOCHS)
SPLIT_FILE = SPLITS_DIR / "brats2021.csv"
# brut et prétraité sur le disque local (data/, hors git) ; résultats dans experiments/<RUN>/ (synchronisés)
os.environ.update(nnunet.nnunet_env(data_dir() / "nnunet", results=ROOT / OUT / "nnUNet_results"))
if COLAB and DRIVE_DIR:
    drive_data.mount_drive()
    drive_data.restore_outputs(OUT, drive_dir=DRIVE_DIR)
    drive_data.restore_outputs(f"experiments/{P1_RUN}", drive_dir=DRIVE_DIR)
    drive_data.prepare_data("brats2021", drive_dir=DRIVE_DIR)
else:  # local : archive du Drive par rclone, jamais de téléchargement implicite
    drive_data.prepare_data("brats2021", drive_dir=None, download=False)
print(f"ROOT={ROOT}  RUN={RUN}  TRAINER={TRAINER}  COLAB={COLAB}")'''

NN_CONVERT = '''# Conversion au format nnU-Net, plan et prétraitement 3d_fullres, pli unique (splits_final.json)
import json
from importlib.metadata import version


def sh(*cmd):
    """Commande nnU-Net (console de l'environnement du noyau) ou autre, arrêt à la première erreur."""
    exe = Path(sys.executable).parent / str(cmd[0])
    cmd = [str(exe) if exe.is_file() else str(cmd[0]), *map(str, cmd[1:])]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


brats_root = data_dir() / load_config("data")["datasets"]["brats2021"]["root"]
fold = nnunet.splits_final(SPLIT_FILE)[0]
if nnunet.preprocessed_cases(os.environ["nnUNet_preprocessed"]) != set(fold["train"]) | set(fold["val"]):
    nnunet.convert(SPLIT_FILE, brats_root, os.environ["nnUNet_raw"])
    sh("nnUNetv2_plan_and_preprocess", "-d", nnunet.DATASET_ID, "-c", nnunet.CONFIGURATION, "-np", NPROC,
       "--verify_dataset_integrity")
else:
    print("prétraitement complet : conversion et plan sautés")
print(nnunet.write_splits_final(SPLIT_FILE, os.environ["nnUNet_preprocessed"]))
Path(OUT).mkdir(parents=True, exist_ok=True)
Path(OUT, "run.json").write_text(json.dumps({
    "run": RUN, "seed": SEED, "trainer": TRAINER, "configuration": nnunet.CONFIGURATION, "fold": 0,
    "split_digest": json.loads((Path(os.environ["nnUNet_raw"]) / nnunet.DATASET_NAME / "dataset.json")
                               .read_text())["split_digest"],
    "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "versions": {m: version(m) for m in ("nnunetv2", "torch", "torchvision")},
}, indent=2) + "\\n")'''

NN_TRAIN = '''# Entraînement, fold 0 = notre pli ; reprise (--c) si un checkpoint existe
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
fold_dir = (Path(os.environ["nnUNet_results"]) / nnunet.DATASET_NAME
            / f"{TRAINER}__nnUNetPlans__{nnunet.CONFIGURATION}" / "fold_0")
final = fold_dir / "checkpoint_final.safetensors"
if final.is_file():
    print(f"{final} : entraînement déjà fini")
else:
    with drive_data.PeriodicSync(OUT, DRIVE_DIR if COLAB else None):
        sh("nnUNetv2_train", nnunet.DATASET_ID, nnunet.CONFIGURATION, 0, "-tr", TRAINER, "-device", DEVICE,
           *(["--c"] if any(fold_dir.glob("checkpoint_*")) else []))'''

NN_PREDICT = '''# Test : nnUNetv2_predict sur test et test_externe, évaluation par scripts/evaluate.py (comme P1)
raw = Path(os.environ["nnUNet_raw"]) / nnunet.DATASET_NAME
if not final.is_file():
    print("entraînement pas fini : test sauté (relancer avec le même RUN)")
else:
    with drive_data.PeriodicSync(OUT, DRIVE_DIR if COLAB else None):
        for split, folder in nnunet.TEST_FOLDERS.items():
            pred = Path(OUT) / "pred" / split
            sh("nnUNetv2_predict", "-i", raw / folder, "-o", pred, "-d", nnunet.DATASET_ID,
               "-c", nnunet.CONFIGURATION, "-f", 0, "-tr", TRAINER, "-device", DEVICE, "--continue_prediction")
            missing = nnunet.missing_predictions(pred, SPLIT_FILE, split)
            assert not missing, f"{split} : {len(missing)} prédictions absentes (ex. {missing[0]})"
            sh(sys.executable, "scripts/evaluate.py", "run", "--dataset", "brats2021", "--split", split,
               "--pred-dir", pred, "--out", Path(OUT) / "eval" / split)'''

NN_COMPARE = '''# Écart apparié nnU-Net − U-Net MONAI (P1) sur les cas communs, par split
for split in nnunet.TEST_FOLDERS:
    a = Path("experiments") / P1_RUN / "eval" / split / "per_case.csv"
    b = Path(OUT) / "eval" / split / "per_case.csv"
    if a.is_file() and b.is_file():
        print(f"--- {split} : {b} − {a}")
        sh(sys.executable, "scripts/evaluate.py", "compare", a, b, "--out", Path(OUT) / "eval" / f"compare_{split}.csv")
    else:
        print(f"{split} : comparaison sautée ({a if not a.is_file() else b} absent)")'''


def _notebook(cells) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata.update({
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    })
    nb.cells = [nbf.v4.new_markdown_cell(cells[0]), *[nbf.v4.new_code_cell(c) for c in cells[1:]]]
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i}"
    return nb


def build() -> nbf.NotebookNode:
    return _notebook([INTRO, SETUP, CONFIG, TRAIN, INFER, RESULTS])


def build_nnunet() -> nbf.NotebookNode:
    return _notebook([NN_INTRO, NN_SETUP, NN_CONVERT, NN_TRAIN, NN_PREDICT, NN_COMPARE])


def main() -> int:
    for out, nb in ((OUT, build()), (OUT_NNUNET, build_nnunet())):
        out.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, out)
        print(f"écrit : {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
