"""Correspondance des cas MSD Task01 BrainTumour ↔ BraTS 2021 (T19g) : mêmes patients, deux jeux.

MSD Task01 reprend des examens de BraTS 2016-2017, renommés `BRATS_001`…`BRATS_484` sans table de
correspondance publiée. La table BraTS 2023 GLI donne l'identifiant BraTS 2017 de 285 cas seulement, et MSD ne
garde pas ces noms : l'appariement se fait donc sur les volumes eux-mêmes, réorientés en RAS (BraTS est en LPS,
MSD en RAS ; `nibabel.as_closest_canonical`). Les deux jeux sont recalés sur le même atlas (240 × 240 × 155 à
1 mm) : après réorientation, un même examen tombe voxel sur voxel.

Deux signatures par cas :
- **image** : la séquence FLAIR, un voxel sur `STEP_IMAGE` par axe, centrée réduite (`image_signature`) ;
  la corrélation de Pearson entre deux signatures (`correlation_matrix`) vaut 1 pour un même examen ;
- **masque** : la tumeur entière (label > 0), un voxel sur `STEP_MASK` par axe, en bits (`mask_signature`) ;
  le Dice entre masques (`dice_matrix`) dit si l'annotation est la même.

Liens (`link`) d'un cas MSD avec son meilleur cas BraTS (corrélation r) :
- `identique` : r ≥ `R_EXAMEN` et mêmes comptes de voxels par label (MSD 1 œdème, 2 non rehaussé, 3 rehaussé ↔
  BraTS 2, 1, 3) : même examen, même masque ;
- `meme_examen` : r ≥ `R_EXAMEN`, masque différent (annotation reprise entre les éditions) ;
- `meme_patient` : `R_PATIENT` ≤ r < `R_EXAMEN` : autre examen, très probablement du même patient ;
- `ambigu` : `R_AMBIGU` ≤ r < `R_PATIENT` : zone où tombent aussi des patients différents ; pas de lien retenu ;
- `absent` : r < `R_AMBIGU`.

`R_PATIENT` est au-dessus de la plus forte corrélation observée entre deux patients BraTS différents (la valeur
mesurée est écrite dans le résumé par `scripts/match_msd_brats.py`). Les liens retenus (r ≥ `R_PATIENT`, entre
MSD et BraTS et entre cas MSD), avec les examens d'un même patient BraTS, forment des **sujets** (`subjects`) :
tous les cas d'un sujet doivent tomber dans le même ensemble, dans MSD comme dans BraTS.

Limite : deux examens d'un même patient à des dates éloignées (opéré entre les deux) se ressemblent moins que
deux patients différents (seconds examens BraTS `-001` : r de 0,65 à 0,92 avec le premier). La corrélation ne
retrouve donc que les examens proches ; les seconds examens BraTS sont groupés par leur nom.

Les tables produites ne contiennent que des identifiants de cas publics (MSD, BraTS 2023) et des scores : ni
centre, ni identifiant local.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

STEP_IMAGE = 4        # 60 × 60 × 39 voxels par cas
STEP_MASK = 2         # 120 × 120 × 78 bits par cas
R_EXAMEN = 0.999
R_PATIENT = 0.95
R_AMBIGU = 0.93
# Label MSD → label BraTS 2023 (MSD : 1 œdème, 2 non rehaussé, 3 rehaussé ; BraTS : 1 nécrose, 2 œdème, 3 rehaussé).
MSD_TO_BRATS = {1: 2, 2: 1, 3: 3}
LIENS = ("identique", "meme_examen", "meme_patient", "ambigu", "absent")
RETENUS = ("identique", "meme_examen", "meme_patient")
SPLIT_ORDER = ("train", "val", "test")
COLUMNS = ["msd_case", "msd_split", "brats_case", "brats_patient", "r", "brats_second", "r_second", "dice",
           "comptes_identiques", "lien", "sujet"]


def _canonical(path: Path):
    import nibabel as nib

    return nib.as_closest_canonical(nib.load(str(path)))


def image_signature(path: Path, channel: int | None = None, step: int = STEP_IMAGE) -> np.ndarray:
    """Volume réorienté en RAS (canal `channel` d'une image 4D), sous-échantillonné, centré réduit (float16)."""
    img = _canonical(path)
    data = img.dataobj[..., channel] if channel is not None else img.dataobj
    x = np.asarray(data, dtype=np.float32)[::step, ::step, ::step].ravel()
    return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float16)


def mask_signature(path: Path, step: int = STEP_MASK) -> np.ndarray:
    """Tumeur entière (label > 0) réorientée en RAS, un voxel sur `step` par axe, compactée en bits (uint8)."""
    m = np.asarray(_canonical(path).dataobj) > 0
    return np.packbits(np.ascontiguousarray(m[::step, ::step, ::step]).ravel())


def correlation_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Corrélation de Pearson entre lignes de `a` et de `b`, signatures déjà centrées réduites."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"signatures incompatibles : {a.shape} et {b.shape}")
    return (a @ b.T / a.shape[1]).astype(np.float64)


def dice_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dice entre chaque ligne de `a` et chaque ligne de `b` (signatures en bits). Deux masques vides : 1."""
    a, b = np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"signatures incompatibles : {a.shape} et {b.shape}")
    na = np.bitwise_count(a).sum(axis=1, dtype=np.int64)
    nb = np.bitwise_count(b).sum(axis=1, dtype=np.int64)
    out = np.empty((len(a), len(b)), dtype=np.float64)
    for i, row in enumerate(a):
        inter = np.bitwise_count(b & row).sum(axis=1, dtype=np.int64)
        den = na[i] + nb
        out[i] = np.where(den > 0, 2 * inter / np.maximum(den, 1), 1.0)
    return out


def same_counts(msd: pd.Series, brats: pd.Series) -> bool:
    """Mêmes nombres de voxels par label, après renumérotation MSD → BraTS (colonnes `label<k>_voxels`)."""
    return all(int(msd[f"label{m}_voxels"]) == int(brats[f"label{b}_voxels"]) for m, b in MSD_TO_BRATS.items())


def classify(r: float, identical_mask: bool) -> str:
    if r >= R_EXAMEN:
        return "identique" if identical_mask else "meme_examen"
    if r >= R_PATIENT:
        return "meme_patient"
    if r >= R_AMBIGU:
        return "ambigu"
    return "absent"


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: str, y: str) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)


def subjects(edges: Iterable[tuple[str, str]], nodes: Iterable[str] = ()) -> dict[str, str]:
    """Composantes connexes : nœud → sujet (le plus petit nœud de sa composante, de façon déterministe)."""
    uf = _UnionFind()
    for n in nodes:
        uf.find(n)
    for x, y in edges:
        uf.union(x, y)
    return {n: uf.find(n) for n in uf.parent}


def msd_node(case: str) -> str:
    return f"msd:{case}"


def brats_node(patient: str) -> str:
    return f"brats:{patient}"


def link_table(r_mb: np.ndarray, r_mm: np.ndarray, dice_mb: np.ndarray | None, msd_cases: list[str],
               brats_cases: list[str], brats_patient: Mapping[str, str], msd_split: Mapping[str, str],
               msd_stats: pd.DataFrame | None = None,
               brats_stats: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Table des liens (une ligne par cas MSD) et carte nœud → sujet.

    `r_mb` : corrélations MSD × BraTS ; `r_mm` : MSD × MSD ; `dice_mb` : Dice des masques MSD × BraTS (pour
    information). Le second candidat est le meilleur cas BraTS d'un autre patient."""
    r_mb, r_mm = np.asarray(r_mb), np.asarray(r_mm)
    patients = np.array([brats_patient[c] for c in brats_cases])
    edges: list[tuple[str, str]] = []
    nodes = [msd_node(c) for c in msd_cases] + [brats_node(p) for p in sorted(set(patients))]
    rows = []
    for i, mc in enumerate(msd_cases):
        order = np.argsort(-r_mb[i], kind="stable")
        best = int(order[0])
        second = next((int(j) for j in order[1:] if patients[j] != patients[best]), None)
        bc = brats_cases[best]
        identical = bool(msd_stats is not None and brats_stats is not None and mc in msd_stats.index
                         and bc in brats_stats.index and same_counts(msd_stats.loc[mc], brats_stats.loc[bc]))
        r1 = float(r_mb[i, best])
        for j in np.flatnonzero(r_mb[i] >= R_PATIENT):
            edges.append((msd_node(mc), brats_node(patients[j])))
        rows.append({"msd_case": mc, "msd_split": msd_split.get(mc, ""), "brats_case": bc,
                     "brats_patient": patients[best], "r": round(r1, 4),
                     "brats_second": brats_cases[second] if second is not None else "",
                     "r_second": round(float(r_mb[i, second]), 4) if second is not None else 0.0,
                     "dice": round(float(dice_mb[i, best]), 4) if dice_mb is not None else np.nan,
                     "comptes_identiques": identical, "lien": classify(r1, identical)})
    iu = np.argwhere(np.triu(r_mm >= R_PATIENT, 1))
    edges += [(msd_node(msd_cases[i]), msd_node(msd_cases[j])) for i, j in iu]
    subject = subjects(edges, nodes)
    df = pd.DataFrame(rows)
    df["sujet"] = df["msd_case"].map(lambda c: subject[msd_node(c)])
    # Un cas sans lien retenu garde son meilleur candidat pour information, mais aucun patient BraTS.
    keep = df["lien"].isin(RETENUS)
    df.loc[~keep, "brats_patient"] = ""
    return df[COLUMNS], subject


def subject_table(subject: Mapping[str, str], msd_split: Mapping[str, str]) -> pd.DataFrame:
    """Une ligne par sujet : cas MSD, patients BraTS, splits MSD rencontrés."""
    groups: dict[str, dict] = {}
    for node, s in subject.items():
        g = groups.setdefault(s, {"sujet": s, "msd": [], "brats": []})
        kind, name = node.split(":", 1)
        g["msd" if kind == "msd" else "brats"].append(name)
    rows = []
    for g in groups.values():
        splits = sorted({msd_split[c] for c in g["msd"] if msd_split.get(c)}, key=SPLIT_ORDER.index)
        rows.append({"sujet": g["sujet"], "msd_cases": " ".join(sorted(g["msd"])),
                     "brats_patients": " ".join(sorted(g["brats"])), "n_msd": len(g["msd"]),
                     "n_brats": len(g["brats"]), "msd_splits": " ".join(splits)})
    return pd.DataFrame(rows).sort_values("sujet").reset_index(drop=True)


def resolve_split(msd_cases: list[str], msd_split: Mapping[str, str]) -> str:
    """Split d'un sujet d'après ses cas MSD : le plus fréquent ; à égalité, train, puis val, puis test."""
    count = Counter(msd_split[c] for c in msd_cases if msd_split.get(c))
    if not count:
        return ""
    return max(SPLIT_ORDER, key=lambda s: (count.get(s, 0), -SPLIT_ORDER.index(s)))


def forced_splits(subject: Mapping[str, str], msd_split: Mapping[str, str]) -> dict[str, str]:
    """Patient BraTS → split imposé par les cas MSD de son sujet (`resolve_split`)."""
    members: dict[str, list[str]] = {}
    for node, s in subject.items():
        if node.startswith("msd:"):
            members.setdefault(s, []).append(node[4:])
    out = {}
    for node, s in subject.items():
        if node.startswith("brats:") and members.get(s):
            split = resolve_split(members[s], msd_split)
            if split:
                out[node[6:]] = split
    return out


def same_patient_map(subject: Mapping[str, str], msd_name: str = "msd_brain",
                     brats_name: str = "brats2021") -> dict[tuple[str, str], str]:
    """Clé commune (le sujet) pour `splits.check_disjoint`, pour les sujets présents dans les deux jeux."""
    kinds: dict[str, set[str]] = {}
    for node, s in subject.items():
        kinds.setdefault(s, set()).add(node.split(":", 1)[0])
    out = {}
    for node, s in subject.items():
        if kinds[s] == {"msd", "brats"}:
            kind, name = node.split(":", 1)
            out[(msd_name if kind == "msd" else brats_name, name)] = s
    return out


def subjects_from_table(table: pd.DataFrame) -> dict[str, str]:
    """Carte nœud → sujet relue depuis la table des sujets écrite par `scripts/match_msd_brats.py`."""
    out = {}
    for row in table.itertuples(index=False):
        for c in str(row.msd_cases).split():
            out[msd_node(c)] = row.sujet
        for p in str(row.brats_patients).split():
            out[brats_node(p)] = row.sujet
    return out


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)
