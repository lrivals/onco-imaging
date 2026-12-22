"""Données synthétiques des tests : séries DICOM CT et volumes NIfTI, jamais de vraies données."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


def write_ct_series(folder: Path, volume: np.ndarray, spacing=(0.7, 0.7, 2.5), origin=(-100.0, -120.0, -300.0),
                    z_positions=None, tilt_mm_per_slice: float = 0.0, intercept: float = -1024.0,
                    shuffle: bool = True, patient_id: str = "SYNTH-0001") -> tuple[str, list[float]]:
    """Écrit `volume` (z, lignes, colonnes, en HU) comme une série CT axiale (orientation
    [1,0,0,0,1,0]) ; renvoie l'UID de série et les positions z écrites."""
    folder.mkdir(parents=True, exist_ok=True)
    nz, nr, nc = volume.shape
    if z_positions is None:
        z_positions = [origin[2] + k * spacing[2] for k in range(nz)]
    series_uid, study_uid = generate_uid(), generate_uid()
    order = np.random.default_rng(0).permutation(nz) if shuffle else np.arange(nz)
    for n, k in enumerate(order):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = pydicom.Dataset()
        ds.file_meta = meta
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID, ds.StudyInstanceUID = series_uid, study_uid
        ds.PatientID, ds.Modality = patient_id, "CT"
        ds.InstanceNumber = int(k) + 1
        ds.ImagePositionPatient = [origin[0] + k * tilt_mm_per_slice, origin[1], float(z_positions[k])]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [spacing[1], spacing[0]]  # (ligne, colonne)
        ds.SliceThickness = spacing[2]
        ds.Rows, ds.Columns = nr, nc
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = intercept, 1
        ds.PixelData = (volume[k] - intercept).astype(np.int16).tobytes()
        ds.save_as(folder / f"{n:04d}.dcm", enforce_file_format=True)
    return series_uid, [float(z) for z in z_positions]


@pytest.fixture
def ct_volume() -> np.ndarray:
    """Petit volume CT (z=6, lignes=8, colonnes=10) dont chaque voxel encode sa position."""
    z, r, c = np.meshgrid(np.arange(6), np.arange(8), np.arange(10), indexing="ij")
    return (z * 100 + r * 10 + c - 1000).astype(np.int16)
