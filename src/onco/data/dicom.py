"""Séries DICOM → NIfTI orienté RAS, avec contrôle d'orientation et d'espacement.

`series_geometry` lit seulement les en-têtes et signale ce qui rendrait la conversion fausse
ou trompeuse : coupes manquantes ou dupliquées, espacement irrégulier, statif incliné
(gantry tilt : l'empilement n'est plus perpendiculaire aux coupes), orientation non
orthonormée. `load_series` empile les coupes dans l'ordre de leur position le long de la
normale ; SimpleITK applique RescaleSlope/Intercept (unités Hounsfield pour le CT).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import SimpleITK as sitk

# Tolérances : au-delà, la géométrie est signalée (issues).
GAP_FACTOR = 1.5          # écart > 1,5 × l'espacement médian : coupe manquante
SPACING_RTOL = 0.01       # écarts entre coupes à ±1 % de la médiane : espacement régulier
TILT_DEG = 0.5            # angle entre la normale aux coupes et l'axe d'empilement


@dataclass
class SeriesGeometry:
    series_uid: str
    n_slices: int
    rows: int
    cols: int
    pixel_spacing: tuple[float, float]       # (ligne, colonne) en mm
    slice_spacing: float                     # médiane des écarts entre positions, mm
    slice_spacing_min: float
    slice_spacing_max: float
    slice_thickness: float | None
    missing_slices: int                      # nombre de coupes manquantes estimé
    duplicate_positions: int
    tilt_deg: float
    orientation: tuple[float, ...]           # ImageOrientationPatient (6 cosinus)
    z_positions: list[float] = field(repr=False, default_factory=list)  # le long de la normale
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("z_positions")
        d["issues"] = ";".join(self.issues)
        return d


def read_headers(paths) -> list[pydicom.Dataset]:
    """En-têtes sans les pixels ; les fichiers non DICOM ou sans position sont ignorés."""
    out = []
    for p in paths:
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True)
        except (pydicom.errors.InvalidDicomError, IsADirectoryError, PermissionError):
            continue
        if "ImagePositionPatient" in ds and "ImageOrientationPatient" in ds:
            ds.filename = str(p)
            out.append(ds)
    return out


def group_by_series(folder: Path) -> dict[str, list[pydicom.Dataset]]:
    """En-têtes d'un dossier (récursif), regroupés par SeriesInstanceUID."""
    groups: dict[str, list[pydicom.Dataset]] = defaultdict(list)
    files = [p for p in Path(folder).rglob("*") if p.is_file()]
    for ds in read_headers(files):
        groups[str(ds.SeriesInstanceUID)].append(ds)
    return dict(groups)


def _normal(iop) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row = np.asarray(iop[:3], float)
    col = np.asarray(iop[3:], float)
    return row, col, np.cross(row, col)


def sort_slices(headers: list[pydicom.Dataset]) -> tuple[list[pydicom.Dataset], np.ndarray]:
    """Coupes triées par position le long de la normale (croissante) et ces positions."""
    _, _, n = _normal(headers[0].ImageOrientationPatient)
    pos = np.array([np.dot(n, np.asarray(h.ImagePositionPatient, float)) for h in headers])
    order = np.argsort(pos, kind="stable")
    return [headers[i] for i in order], pos[order]


def series_geometry(headers: list[pydicom.Dataset]) -> SeriesGeometry:
    if not headers:
        raise ValueError("série vide")
    issues: list[str] = []
    headers, z = sort_slices(headers)
    h0 = headers[0]
    iop = tuple(float(v) for v in h0.ImageOrientationPatient)
    row, col, normal = _normal(iop)
    if abs(np.dot(row, col)) > 1e-3 or abs(np.linalg.norm(row) - 1) > 1e-3 or abs(np.linalg.norm(col) - 1) > 1e-3:
        issues.append("orientation_non_orthonormee")
    if any(tuple(float(v) for v in h.ImageOrientationPatient) != iop for h in headers):
        if any(np.max(np.abs(np.asarray(h.ImageOrientationPatient, float) - iop)) > 1e-4 for h in headers):
            issues.append("orientation_variable")
    if len({(int(h.Rows), int(h.Columns)) for h in headers}) > 1:
        issues.append("taille_de_coupe_variable")
    ps = tuple(float(v) for v in h0.PixelSpacing)
    gaps = np.diff(z)
    dup = int(np.sum(np.abs(gaps) < 1e-3))
    if dup:
        issues.append(f"positions_dupliquees:{dup}")
    real = gaps[np.abs(gaps) >= 1e-3]
    if len(real):
        med = float(np.median(real))
        gmin, gmax = float(real.min()), float(real.max())
        missing = int(np.sum(np.round(real[real > GAP_FACTOR * med] / med) - 1))
        if missing:
            issues.append(f"coupes_manquantes:{missing}")
        elif gmax - gmin > SPACING_RTOL * med:
            issues.append("espacement_irregulier")
    else:
        med = gmin = gmax = float("nan")
        missing = 0
        if len(headers) > 1:
            issues.append("espacement_nul")
    tilt = 0.0
    if len(headers) > 1:
        p0 = np.asarray(headers[0].ImagePositionPatient, float)
        p1 = np.asarray(headers[-1].ImagePositionPatient, float)
        step = p1 - p0
        if np.linalg.norm(step) > 0:
            cos = abs(np.dot(step / np.linalg.norm(step), normal))
            tilt = float(np.degrees(np.arccos(min(1.0, cos))))
            if tilt > TILT_DEG:
                issues.append(f"statif_incline:{tilt:.1f}deg")
    thick = float(h0.SliceThickness) if "SliceThickness" in h0 and h0.SliceThickness not in ("", None) else None
    return SeriesGeometry(
        series_uid=str(h0.SeriesInstanceUID), n_slices=len(headers), rows=int(h0.Rows),
        cols=int(h0.Columns), pixel_spacing=ps, slice_spacing=med, slice_spacing_min=gmin,
        slice_spacing_max=gmax, slice_thickness=thick, missing_slices=missing,
        duplicate_positions=dup, tilt_deg=tilt, orientation=iop, z_positions=z.tolist(),
        issues=issues)


def kept_slices(headers: list[pydicom.Dataset]) -> list[pydicom.Dataset]:
    """Coupes dans l'ordre de `sort_slices`, doublons de position retirés (premier gardé) :
    ce sont les coupes du volume, dans l'ordre de son 3e axe avant réorientation."""
    headers, z = sort_slices(headers)
    keep = [0] + [i for i in range(1, len(z)) if abs(z[i] - z[i - 1]) >= 1e-3]
    return [headers[i] for i in keep]


def load_series(headers: list[pydicom.Dataset], dtype=sitk.sitkInt16) -> sitk.Image:
    """Volume d'une série, coupes de `kept_slices` (positions croissantes le long de la
    normale). Valeurs après Rescale (HU pour le CT), converties en `dtype`."""
    files = [h.filename for h in kept_slices(headers)]
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    img = reader.Execute()
    if dtype is not None and img.GetPixelID() != dtype:
        img = sitk.Cast(sitk.Round(img) if img.GetPixelID() in (sitk.sitkFloat32, sitk.sitkFloat64) else img, dtype)
    return img


def to_ras(img: sitk.Image) -> sitk.Image:
    """Réoriente pour que nibabel lise des axes (R, A, S) : convention commune du projet."""
    return sitk.DICOMOrient(img, "RAS")


def write_nifti(img: sitk.Image, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name.replace(".nii.gz", ".part.nii.gz"))
    sitk.WriteImage(img, str(tmp), useCompression=True)
    tmp.replace(path)
    return path


def nifti_geometry(path: Path) -> dict:
    """Forme, espacement et axes (codes nibabel) d'un NIfTI, sans lire les voxels."""
    img = nib.load(str(path))
    return {
        "shape": tuple(int(s) for s in img.shape),
        "spacing": tuple(round(float(z), 4) for z in img.header.get_zooms()[:3]),
        "axcodes": "".join(nib.aff2axcodes(img.affine)),
        "dtype": str(img.get_data_dtype()),
    }
