"""Medical Segmentation Decathlon : index des cas (dataset.json) et identifiants patients.

Dans MSD, un cas annoté = un volume = un patient : l'identifiant de cas (BRATS_001, liver_0)
sert d'identifiant patient. Les cas `imagesTs` n'ont pas de label publié : ils restent hors
des splits (évaluation seulement par le serveur du challenge).

Attention, MSD Task01 (BrainTumour) reprend des cas de BraTS 2016-2017 : ces patients sont
aussi dans BraTS 2021 (docs/donnees.md). Ne pas entraîner sur l'un et tester sur l'autre
sans table de correspondance.
"""

from __future__ import annotations

import json
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com"
TASKS = {"msd_brain": "Task01_BrainTumour", "msd_liver": "Task03_Liver"}


def case_id(path: str) -> str:
    """'./imagesTr/BRATS_001.nii.gz' → 'BRATS_001'."""
    name = Path(path).name
    return name[: -len(".nii.gz")] if name.endswith(".nii.gz") else Path(name).stem


def read_index(dataset_json: Path | dict) -> dict:
    meta = dataset_json if isinstance(dataset_json, dict) else json.loads(Path(dataset_json).read_text())
    if meta["numTraining"] != len(meta["training"]) or meta["numTest"] != len(meta["test"]):
        raise ValueError("dataset.json incohérent (numTraining/numTest)")
    return meta


def training_cases(meta: dict, root: Path | None = None) -> pd.DataFrame:
    """Cas annotés : case_id, patient_id, image, label (chemins absolus si `root`)."""
    rows = []
    for entry in meta["training"]:
        cid = case_id(entry["image"])
        if case_id(entry["label"]) != cid:
            raise ValueError(f"image et label ne correspondent pas : {entry}")
        img, lab = entry["image"], entry["label"]
        if root is not None:
            img, lab = str((Path(root) / img).resolve()), str((Path(root) / lab).resolve())
        rows.append({"case_id": cid, "patient_id": cid, "image": img, "label": lab})
    return pd.DataFrame(rows)


def fetch_dataset_json(task: str, url: str = MSD_URL, max_members: int = 20) -> dict:
    """Lit dataset.json en tête du tar MSD, en flux, sans télécharger le reste (quelques Ko)."""
    with urllib.request.urlopen(f"{url}/{task}.tar", timeout=60) as resp, \
            tarfile.open(fileobj=resp, mode="r|") as tf:
        for i, member in enumerate(tf):
            if member.name == f"{task}/dataset.json":
                return json.load(tf.extractfile(member))
            if i >= max_members:
                break
    raise FileNotFoundError(f"{task}/dataset.json absent des {max_members} premières entrées")
