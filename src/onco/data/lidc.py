"""LIDC-IDRI : annotations des nodules (pylidc) et masques de consensus.

pylidc embarque la base des annotations XML de LIDC (contours de 4 radiologues au plus par
nodule de 3 mm ou plus) : tableaux des scans et des nodules sans les DICOM. Ses masques
sont indexés (ligne, colonne, k) avec k le rang de la coupe dans `scan.slice_zvals`
(positions z croissantes) ; `place_nodules` les reporte dans un volume converti en faisant
correspondre les positions z, et refuse si elles ne concordent pas.

pylidc 0.2.3 utilise des alias numpy retirés (np.int, np.float, np.bool) : `load_pylidc`
leur donne un numpy de compatibilité limité à ses propres modules.
"""

from __future__ import annotations

import hashlib
import sys
import types
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from onco.data import dicom

MIN_READERS = 1        # un nodule annoté par au moins 1 radiologue (LIDC : 1 à 4 lecteurs)
CONSENSUS = 0.5        # voxel du masque si au moins 50 % des lecteurs du nodule l'ont tracé


def case_id(patient_id: str, series_uid: str) -> str:
    """Identifiant de cas lisible et unique : patient + empreinte de la série."""
    return f"{patient_id}_{hashlib.sha1(series_uid.encode()).hexdigest()[:8]}"


class _NumpyCompat(types.ModuleType):
    int = int
    float = float
    bool = bool

    def __getattr__(self, name):
        return getattr(np, name)


def load_pylidc():
    """Importe pylidc et ses sous-modules avec les alias numpy dont il a besoin."""
    import pylidc
    import pylidc.utils  # noqa: F401  (consensus)

    compat = _NumpyCompat("numpy_compat_pylidc")
    for name, mod in list(sys.modules.items()):
        if name.startswith("pylidc") and getattr(mod, "np", None) is np:
            mod.np = compat
    return pylidc


def scan_table(pl=None) -> pd.DataFrame:
    """Un scan par ligne : géométrie connue de pylidc et nombre d'annotations."""
    pl = pl or load_pylidc()
    rows = []
    for s in pl.query(pl.Scan).order_by(pl.Scan.patient_id, pl.Scan.series_instance_uid):
        z = s.slice_zvals
        rows.append({
            "case_id": case_id(s.patient_id, s.series_instance_uid),
            "patient_id": s.patient_id,
            "series_uid": s.series_instance_uid,
            "slice_thickness": float(s.slice_thickness),
            "pixel_spacing": float(s.pixel_spacing),
            "slice_spacing": float(np.median(np.diff(z))) if len(z) > 1 else np.nan,
            "n_slices": int(len(z)),
            "contrast_used": bool(s.contrast_used),
            "n_annotations": len(s.annotations),
        })
    return pd.DataFrame(rows)


def nodule_table(pl=None, scans: Sequence | None = None) -> pd.DataFrame:
    """Un nodule (groupe d'annotations de lecteurs différents) par ligne, avec médianes des
    mesures des lecteurs : diamètre (mm), volume (mm³), malignité (1-5), subtilité (1-5)."""
    pl = pl or load_pylidc()
    if scans is None:
        scans = pl.query(pl.Scan).order_by(pl.Scan.patient_id, pl.Scan.series_instance_uid).all()
    rows = []
    for s in scans:
        z = s.slice_zvals
        for n, anns in enumerate(s.cluster_annotations(verbose=False)):
            cent = np.mean([a.centroid for a in anns], axis=0)  # (i, j, k)
            k = float(cent[2])
            rows.append({
                "case_id": case_id(s.patient_id, s.series_instance_uid),
                "patient_id": s.patient_id,
                "series_uid": s.series_instance_uid,
                "nodule": n,
                "n_readers": len(anns),
                "diameter_mm": float(np.median([a.diameter for a in anns])),
                "volume_mm3": float(np.median([a.volume for a in anns])),
                "malignancy": float(np.median([a.malignancy for a in anns])),
                "subtlety": float(np.median([a.subtlety for a in anns])),
                "centroid_row": float(cent[0]),
                "centroid_col": float(cent[1]),
                "centroid_z_mm": float(np.interp(k, np.arange(len(z)), z)),
            })
    return pd.DataFrame(rows)


def patient_strata(nodules: pd.DataFrame, patients: Sequence[str]) -> dict[str, str]:
    """Strate de découpage : le patient a-t-il au moins un nodule annoté (≥ 3 mm) ?"""
    with_nodule = set(nodules["patient_id"]) if len(nodules) else set()
    return {p: ("nodule" if p in with_nodule else "sans_nodule") for p in patients}


def z_index_map(source_z: Sequence[float], target_z: Sequence[float], tol: float) -> np.ndarray:
    """Pour chaque position de `source_z`, le rang de la position la plus proche dans
    `target_z`. Lève ValueError si une position n'a pas de correspondant à `tol` mm près."""
    source_z = np.asarray(source_z, float)
    target_z = np.asarray(target_z, float)
    idx = np.abs(source_z[:, None] - target_z[None, :]).argmin(axis=1)
    err = np.abs(target_z[idx] - source_z)
    if err.size and err.max() > tol:
        bad = int(err.argmax())
        raise ValueError(f"position z {source_z[bad]:.2f} mm sans coupe correspondante (écart {err.max():.2f} mm)")
    return idx


def place_nodules(shape_zrc: tuple[int, int, int], volume_z: Sequence[float],
                  scan_z: Sequence[float], nodules: Sequence[tuple[np.ndarray, tuple]],
                  tol: float | None = None) -> np.ndarray:
    """Masque d'instances (0 fond, n+1 pour le nodule n) dans l'indexation (z, ligne, colonne)
    du volume converti.

    `nodules` : (masque booléen (i, j, k), bbox (slice_i, slice_j, slice_k)) comme rendus par
    `pylidc.utils.consensus`, k étant le rang dans `scan_z`."""
    volume_z = np.asarray(volume_z, float)
    if tol is None:
        # abs : le volume peut être empilé en z décroissant (normale aux coupes vers les pieds).
        tol = 0.25 * abs(float(np.median(np.diff(volume_z)))) if len(volume_z) > 1 else 0.1
    kmap = z_index_map(scan_z, volume_z, tol)
    out = np.zeros(shape_zrc, dtype=np.uint8)
    for n, (mask, bbox) in enumerate(nodules, start=1):
        si, sj, sk = bbox
        ks = kmap[np.arange(sk.start, sk.stop)]
        sub = np.transpose(np.asarray(mask, bool), (2, 0, 1))  # (k, i, j)
        for kk, plane in zip(ks, sub):
            region = out[kk, si, sj]
            region[plane & (region == 0)] = n
    return out


def convert_series(headers, out_dir: Path, cid: str, scan_z: Sequence[float] | None,
                   nodules: Sequence[tuple[np.ndarray, tuple]]) -> dict:
    """Une série CT → images/<cid>.nii.gz (HU, int16), labels/<cid>.nii.gz (0/1) et
    instances/<cid>.nii.gz (0, 1..n par nodule), tous orientés RAS sur la même grille.

    `scan_z` : positions z du scan pylidc (None : pas d'annotation, masques vides).
    Renvoie une ligne de rapport (géométrie, problèmes, nodules placés)."""
    geo = dicom.series_geometry(headers)
    ct = dicom.load_series(headers)
    shape_zrc = tuple(reversed(ct.GetSize()))
    kept_z = [float(h.ImagePositionPatient[2]) for h in dicom.kept_slices(headers)]
    if len(nodules) > 255:
        raise ValueError("plus de 255 nodules")
    status = "ok"
    instances = np.zeros(shape_zrc, np.uint8)
    if scan_z is not None and len(nodules):
        try:
            instances = place_nodules(shape_zrc, kept_z, scan_z, nodules)
        except ValueError as e:
            status = f"masque_non_place: {e}"
    images = {"images": ct}
    for name, arr in (("labels", (instances > 0).astype(np.uint8)), ("instances", instances)):
        img = sitk.GetImageFromArray(arr)
        img.CopyInformation(ct)
        images[name] = img
    for name, img in images.items():
        dicom.write_nifti(dicom.to_ras(img), Path(out_dir) / name / f"{cid}.nii.gz")
    row = {"case_id": cid, **geo.summary(), "mask_status": status,
           "nodules": int(len(nodules)), "nodules_placed": int(len(np.unique(instances)) - 1),
           "nodule_voxels": int((instances > 0).sum())}
    if status != "ok":
        row["issues"] = ";".join(filter(None, [row["issues"], "masque_non_place"]))
    return row



def excluded_cases(processed_dir: Path) -> dict[str, str]:
    """Cas convertis à écarter, d'après `conversion.csv` : masques non placés (labels vides
    alors que le scanner a des nodules) ou conversion en erreur. {case_id: raison}."""
    report = Path(processed_dir) / "conversion.csv"
    if not report.is_file():
        return {}
    df = pd.read_csv(report, dtype=str, keep_default_na=False)
    out = {}
    for row in df.to_dict("records"):
        status, error = row.get("mask_status", ""), row.get("error", "")
        if error:
            out[row["case_id"]] = error
        elif status not in ("", "ok"):
            out[row["case_id"]] = status
    return out

AGREEMENT_LEVELS = (1, 2, 3, 4)  # vérités de P5 : nodules tracés par au moins k lecteurs


def read_nodules(processed_dir: Path) -> pd.DataFrame:
    """nodules.csv de scripts/convert_lidc.py (une ligne par nodule, `nodule` numéroté à partir de 0 par scan)."""
    df = pd.read_csv(Path(processed_dir) / "nodules.csv")
    missing = {"case_id", "nodule", "n_readers", "diameter_mm"} - set(df.columns)
    if missing:
        raise ValueError(f"nodules.csv : colonnes absentes {sorted(missing)}")
    if df.duplicated(["case_id", "nodule"]).any():
        raise ValueError("nodules.csv : (case_id, nodule) en double")
    return df


def case_nodules(nodules: pd.DataFrame, cid: str) -> pd.DataFrame:
    """Nodules d'un cas, triés par `nodule`. La valeur d'instance du nodule n est n + 1 : `nodule_table` numérote
    les groupes de `cluster_annotations` à partir de 0, `consensus_nodules` parcourt les mêmes groupes dans le même
    ordre (`MIN_READERS` = 1 n'en écarte aucun) et `place_nodules` écrit n + 1. Un nodule absent du volume (masque
    vide ou recouvert par un voisin, `place_nodules` n'écrase pas) a 0 voxel."""
    return nodules[nodules["case_id"] == cid].sort_values("nodule").reset_index(drop=True)


def consensus_nodules(scan, pl=None, clevel: float = CONSENSUS) -> list[tuple[np.ndarray, tuple]]:
    """Masques de consensus (≥ `clevel` des lecteurs) des nodules d'un scan pylidc."""
    pl = pl or load_pylidc()
    out = []
    for anns in scan.cluster_annotations(verbose=False):
        if len(anns) < MIN_READERS:
            continue
        cmask, cbbox, _ = pl.utils.consensus(anns, clevel=clevel, pad=None)
        out.append((cmask, cbbox))
    return out
