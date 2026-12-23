"""BraTS au format nnU-Net v2 (lot L7, protocole P3) : conversion, pli unique, relecture des prédictions.

Dossier brut `<nnUNet_raw>/Dataset501_BraTS2021/` :

- `imagesTr/`, `labelsTr/` : cas `train` et `val` du split (data/splits/brats2021.csv) ;
- `imagesTs_test/`, `imagesTs_test_externe/` : images seules des deux tests, jamais dans imagesTr ni dans le pli ;
- canaux dans l'ordre de `onco.data.brats.CHANNELS` (`_0000` FLAIR, `_0001` T1, `_0002` T1c, `_0003` T2) ;
- liens symboliques vers les fichiers BraTS (option copie). Une segmentation au format 2021 (rehaussement = 4) est
  réécrite 4 → 3 (`LABEL_MAP_2021`), jamais liée ;
- `dataset.json` en régions (WT, TC, ET) : nnU-Net entraîne une sortie sigmoïde par région, et `regions_class_order`
  la ramène à une carte de labels 0-3 dans la numérotation de configs/data.yaml (WT seule → 2 œdème, TC → 1
  nécrose, ET → 3), lue telle quelle par `scripts/evaluate.py`.

Le split de P1 passe à nnU-Net par `splits_final.json` (un seul pli : train contre val), posé dans
`<nnUNet_preprocessed>/Dataset501_BraTS2021/` après le plan : sans lui, nnU-Net tirerait sa propre CV à 5 plis.
Les prédictions de `nnUNetv2_predict` s'appellent `<case_id>.nii.gz` : `scripts/evaluate.py run --pred-dir` les lit
sans renommage.

Aucune dépendance à nnunetv2 : ce module s'importe dans l'environnement habituel (tests, conversion).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from onco.data import brats
from onco.data.splits import EXTERNAL, check_no_leak, load_split, split_digest

DATASET_ID = 501
DATASET_NAME = f"Dataset{DATASET_ID:03d}_BraTS2021"
CONFIGURATION = "3d_fullres"
FILE_ENDING = ".nii.gz"
CHANNEL_NAMES = {str(i): name for i, name in enumerate(("FLAIR", "T1", "T1c", "T2"))}  # ordre de brats.CHANNELS
REGION_NAMES = {"WT": "whole_tumor", "TC": "tumor_core", "ET": "enhancing_tumor"}
TRAIN_SPLITS = ("train", "val")
TEST_FOLDERS = {"test": "imagesTs_test", EXTERNAL: "imagesTs_test_externe"}
# Trainers de nnunetv2 2.9.2 à nombre d'epochs fixé (training_length/nnUNetTrainer_Xepochs.py) ; défaut : 1000.
EPOCH_TRAINERS = {1: "nnUNetTrainer_1epoch", **{n: f"nnUNetTrainer_{n}epochs"
                                                for n in (2, 5, 10, 20, 50, 100, 250, 500, 750, 2000, 4000, 8000)}}
DEFAULT_TRAINER = "nnUNetTrainer"


def nnunet_labels() -> dict:
    """Labels du dataset.json : fond, puis une région par entrée de brats.REGIONS (ordre WT, TC, ET)."""
    return {"background": 0, **{REGION_NAMES[r]: list(v) for r, v in brats.REGIONS.items()}}


def regions_class_order() -> list[int]:
    """Label écrit pour chaque région, dans l'ordre du dataset.json. nnU-Net les applique dans cet ordre (une
    région écrase les précédentes) : chaque région garde le seul label que les suivantes ne couvrent pas."""
    regions = list(brats.REGIONS.values())
    order = []
    for i, labels in enumerate(regions):
        own = set(labels) - {lab for later in regions[i + 1:] for lab in later}
        if len(own) != 1:
            raise ValueError(f"région {labels} : pas de label propre une fois les suivantes appliquées ({own})")
        order.append(own.pop())
    return order


def trainer_name(epochs: int | None = None) -> str:
    """Trainer nnU-Net existant pour `epochs` (None : nnUNetTrainer, 1000 epochs). nnU-Net n'a pas d'option
    --epochs : une variante courte passe par un de ses trainers à durée fixée."""
    if epochs is None:
        return DEFAULT_TRAINER
    if epochs not in EPOCH_TRAINERS:
        raise ValueError(f"pas de trainer nnU-Net à {epochs} epochs ; possibles : {sorted(EPOCH_TRAINERS)}")
    return EPOCH_TRAINERS[epochs]


def nnunet_env(base: Path, results: Path | None = None) -> dict:
    """Variables nnUNet_raw, nnUNet_preprocessed (sous `base`) et nnUNet_results (`results`, sinon sous `base`)."""
    base = Path(base)
    return {"nnUNet_raw": str(base / "nnUNet_raw"), "nnUNet_preprocessed": str(base / "nnUNet_preprocessed"),
            "nnUNet_results": str(results or base / "nnUNet_results")}


def _place(src: str, dst: Path, copy: bool) -> None:
    if copy:
        shutil.copyfile(src, dst)
    else:
        dst.symlink_to(os.path.abspath(src))


def _write_label(src: str, dst: Path, version: str, copy: bool) -> bool:
    """Segmentation dans labelsTr ; renvoie True si elle a été réécrite (format 2021, 4 → 3)."""
    if version != "2021":
        _place(src, dst, copy)
        return False
    img = nib.load(src)
    seg = np.asanyarray(img.dataobj)
    out = seg.copy()
    for orig, target in brats.LABEL_MAP_2021.items():
        out[seg == orig] = target
    nib.save(nib.Nifti1Image(out, img.affine, img.header), str(dst))
    return True


def convert(split_file: Path, brats_root: Path, raw_root: Path, copy: bool = False) -> dict:
    """Écrit `<raw_root>/Dataset501_BraTS2021/` depuis le split et les cas BraTS de `brats_root`.

    Les dossiers d'images et de labels sont refaits à neuf : un cas sorti du split n'y reste pas. Renvoie un
    résumé (effectifs par dossier, segmentations réécrites)."""
    split = load_split(split_file)
    index = brats.find_cases(brats_root).set_index("case_id")
    unknown = sorted(set(split["case_id"]) - set(index.index))
    if unknown:
        raise FileNotFoundError(f"{len(unknown)} cas du split absents de {brats_root} (ex. {unknown[0]})")
    out = Path(raw_root) / DATASET_NAME
    folders = {"imagesTr": out / "imagesTr", "labelsTr": out / "labelsTr",
               **{s: out / name for s, name in TEST_FOLDERS.items()}}
    for folder in folders.values():
        if folder.is_dir():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
    train = split.loc[split["split"].isin(TRAIN_SPLITS), "case_id"].tolist()
    relabeled = []
    for s, cases in [("imagesTr", train), *[(t, split.loc[split["split"] == t, "case_id"].tolist())
                                            for t in TEST_FOLDERS]]:
        for cid in cases:
            for c, src in enumerate(index.at[cid, "image"]):
                _place(src, folders[s] / f"{cid}_{c:04d}{FILE_ENDING}", copy)
            if s == "imagesTr" and _write_label(index.at[cid, "label"], folders["labelsTr"] / f"{cid}{FILE_ENDING}",
                                                index.at[cid, "version"], copy):
                relabeled.append(cid)
    dataset = {
        "channel_names": dict(CHANNEL_NAMES),
        "labels": nnunet_labels(),
        "regions_class_order": regions_class_order(),
        "numTraining": len(train),
        "file_ending": FILE_ENDING,
        "name": DATASET_NAME,
        "description": "BraTS 2021 (format BraTS 2023 GLI) : train + val du split de P1 ; test et test_externe "
                       "(centre 18) hors de imagesTr. Sortie : labels 0-3 de configs/data.yaml.",
        "licence": "conditions de BraTS sur Synapse (docs/donnees.md)",
        "split_file": Path(split_file).name,
        "split_digest": split_digest(split),
    }
    (out / "dataset.json").write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {"dataset": DATASET_NAME, "imagesTr": len(train),
               **{name: int((split["split"] == s).sum()) for s, name in TEST_FOLDERS.items()},
               "relabeled_2021": len(relabeled), "copy": copy}
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def splits_final(split_file: Path) -> list[dict]:
    """Pli unique de nnU-Net tiré du split : [{"train": [...], "val": [...]}] (cas triés). Aucun cas de test ni
    de test_externe ; aucun patient dans deux ensembles (check_no_leak sur tout le split)."""
    split = load_split(split_file)
    check_no_leak(split)
    fold = {s: sorted(split.loc[split["split"] == s, "case_id"]) for s in TRAIN_SPLITS}
    held_out = set(split.loc[~split["split"].isin(TRAIN_SPLITS), "case_id"])
    if set(fold["train"]) & set(fold["val"]) or held_out & (set(fold["train"]) | set(fold["val"])):
        raise ValueError("pli nnU-Net : un cas dans deux ensembles")
    if not fold["train"] or not fold["val"]:
        raise ValueError(f"pli nnU-Net vide : {[s for s in TRAIN_SPLITS if not fold[s]]}")
    return [fold]


def preprocessed_cases(preprocessed_root: Path, configuration: str = CONFIGURATION,
                       plans: str = "nnUNetPlans") -> set[str]:
    """Cas déjà prétraités (un fichier de propriétés par cas : `<cas>_properties.json` en 2.9, `.pkl` avant)."""
    folder = Path(preprocessed_root) / DATASET_NAME / f"{plans}_{configuration}"
    if not folder.is_dir():
        return set()
    return ({p.name[: -len("_properties.json")] for p in folder.glob("*_properties.json")}
            | {p.name[: -len(".pkl")] for p in folder.glob("*.pkl")})


def write_splits_final(split_file: Path, preprocessed_root: Path) -> Path:
    """Pose splits_final.json dans `<preprocessed_root>/Dataset501_BraTS2021/` (après le plan, avant
    l'entraînement). Si le prétraitement 3d_fullres existe, ses cas doivent être exactement ceux du pli."""
    fold = splits_final(split_file)
    folder = Path(preprocessed_root) / DATASET_NAME
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} absent : lancer d'abord nnUNetv2_plan_and_preprocess -d {DATASET_ID}")
    done = preprocessed_cases(preprocessed_root)
    expected = set(fold[0]["train"]) | set(fold[0]["val"])
    if done and done != expected:
        raise ValueError(f"prétraitement et pli différents : {len(done - expected)} cas en trop, "
                         f"{len(expected - done)} manquants ; refaire la conversion et le prétraitement")
    path = folder / "splits_final.json"
    path.write_text(json.dumps(fold, indent=2) + "\n", encoding="utf-8")
    return path


def missing_predictions(pred_dir: Path, split_file: Path, split: str) -> list[str]:
    """Cas de `split` sans prédiction `<case_id>.nii.gz` dans `pred_dir` (nom écrit par nnUNetv2_predict)."""
    cases = load_split(split_file).query("split == @split")["case_id"]
    return [c for c in cases if not (Path(pred_dir) / f"{c}{FILE_ENDING}").is_file()]
