"""BraTS (cohorte 2021, livrée au format BraTS 2023 GLI) : index des cas, séquences, labels.

Un cas est un dossier de cinq NIfTI : quatre séquences et la segmentation.

- format 2023 (`BraTS-GLI-00000-000/BraTS-GLI-00000-000-{t2f,t1n,t1c,t2w,seg}.nii.gz`) : labels 1 nécrose,
  2 œdème, 3 rehaussement ;
- format 2021 (`BraTS2021_00000/BraTS2021_00000_{flair,t1,t1ce,t2,seg}.nii.gz`) : rehaussement codé 4. Le
  chargeur le renumérote en 3 (`LABEL_MAP_2021`), pour que les classes restent contiguës (0 à 3).

Régions évaluées : WT = 1+2+3, TC = 1+3, ET = 3. Les séquences sont empilées dans l'ordre de MSD Brain
(FLAIR, T1, T1 injecté, T2) : un modèle passe d'un jeu à l'autre sans permuter ses canaux d'entrée.

Les fichiers sont en LPS ; la boucle d'entraînement les réoriente en RAS (`Orientationd`), comme MSD.
Le dernier bloc du nom de cas 2023 est le numéro d'examen : `BraTS-GLI-00008-001` est le même patient que
`BraTS-GLI-00008-000`. Le split par patient (T19g) s'appuie sur `patient_id`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

LABELS = {0: "fond", 1: "necrose", 2: "oedeme", 3: "tumeur_rehaussee"}
REGIONS = {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}
LABEL_MAP_2021 = {4: 3}
# Labels et régions tels qu'écrits dans les fichiers, selon le format (statistiques sur les données brutes).
RAW_LABELS = {"2023": LABELS, "2021": {0: "fond", 1: "necrose", 2: "oedeme", 4: "tumeur_rehaussee"}}
RAW_REGIONS = {"2023": REGIONS, "2021": {"WT": [1, 2, 4], "TC": [1, 4], "ET": [4]}}
# Ordre des canaux (celui de MSD Task01 : FLAIR, T1w, T1gd, T2w), suffixe du fichier selon le format.
CHANNELS = ("flair", "t1", "t1c", "t2")
SUFFIXES = {"2023": {"flair": "t2f", "t1": "t1n", "t1c": "t1c", "t2": "t2w", "seg": "seg"},
            "2021": {"flair": "flair", "t1": "t1", "t1c": "t1ce", "t2": "t2", "seg": "seg"}}
SEPARATOR = {"2023": "-", "2021": "_"}
_RE_2023 = re.compile(r"^(BraTS-[A-Z]+-\d+)-(\d+)$")
_RE_2021 = re.compile(r"^BraTS2021_\d+$")


def case_version(case_id: str) -> str:
    """'BraTS-GLI-00000-000' → '2023' ; 'BraTS2021_00000' → '2021'."""
    if _RE_2023.match(case_id):
        return "2023"
    if _RE_2021.match(case_id):
        return "2021"
    raise ValueError(f"nom de cas BraTS inconnu : {case_id}")


def patient_id(case_id: str) -> str:
    """Patient d'un cas : sans le numéro d'examen en 2023 ; le cas lui-même en 2021."""
    m = _RE_2023.match(case_id)
    return m.group(1) if m else case_id


def case_files(folder: Path, case_id: str | None = None) -> dict:
    """Chemins des quatre séquences (dans l'ordre de CHANNELS) et de la segmentation d'un dossier de cas."""
    folder = Path(folder)
    cid = case_id or folder.name
    version = case_version(cid)
    suf, sep = SUFFIXES[version], SEPARATOR[version]
    path = lambda key: str(folder / f"{cid}{sep}{suf[key]}.nii.gz")  # noqa: E731
    return {"case_id": cid, "patient_id": patient_id(cid), "version": version,
            "image": [path(c) for c in CHANNELS], "label": path("seg")}


def find_cases(root: Path) -> pd.DataFrame:
    """Tous les cas sous `root` (dossiers qui contiennent une segmentation), triés par case_id.

    Colonnes : case_id, patient_id, version, image (liste de 4 chemins), label."""
    rows = []
    for seg in sorted(Path(root).rglob("*seg.nii.gz")):
        if seg.name.startswith("._"):  # métadonnées macOS des archives
            continue
        cid = seg.name[: -len("seg.nii.gz")].rstrip("-_")
        rows.append(case_files(seg.parent, cid))
    df = pd.DataFrame(rows, columns=["case_id", "patient_id", "version", "image", "label"])
    if df["case_id"].duplicated().any():
        raise ValueError(f"cas en double sous {root} : {df.loc[df['case_id'].duplicated(), 'case_id'].tolist()[:5]}")
    return df.sort_values("case_id").reset_index(drop=True)
