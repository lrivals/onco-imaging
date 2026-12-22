"""Conversion DICOM → NIfTI RAS et contrôles de géométrie, sur des séries synthétiques."""

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from conftest import write_ct_series
from onco.data.dicom import (group_by_series, load_series, nifti_geometry, series_geometry, to_ras,
                             write_nifti)


def test_regular_series_roundtrip_ras(tmp_path, ct_volume):
    uid, _ = write_ct_series(tmp_path / "s", ct_volume)
    groups = group_by_series(tmp_path / "s")
    assert list(groups) == [uid]
    geo = series_geometry(groups[uid])
    assert geo.ok, geo.issues
    assert geo.n_slices == 6 and geo.slice_spacing == 2.5 and geo.pixel_spacing == (0.7, 0.7)

    img = load_series(groups[uid])
    # Coupes remises dans l'ordre (fichiers écrits mélangés) et valeurs en HU.
    np.testing.assert_array_equal(sitk.GetArrayFromImage(img), ct_volume)

    out = write_nifti(to_ras(img), tmp_path / "ct.nii.gz")
    g = nifti_geometry(out)
    assert g["axcodes"] == "RAS"
    assert g["shape"] == (10, 8, 6)  # (x, y, z) côté nibabel
    assert g["spacing"] == (0.7, 0.7, 2.5)
    nii = nib.load(str(out))
    data = np.asarray(nii.dataobj)
    # Le voxel le plus à gauche-postérieur-inférieur en LPS devient (x max, y max, 0) en RAS.
    assert data[-1, -1, 0] == ct_volume[0, 0, 0]
    # Coordonnées monde : le centre du voxel d'origine DICOM est à (-100, -120, -300) LPS,
    # soit (100, 120, -300) en RAS.
    world = nii.affine @ np.array([9, 7, 0, 1])
    np.testing.assert_allclose(world[:3], [100, 120, -300], atol=1e-3)


def test_missing_slice_detected(tmp_path, ct_volume):
    z = [0, 2.5, 5, 10, 12.5, 15]  # une coupe manquante à 7,5
    uid, _ = write_ct_series(tmp_path / "s", ct_volume, z_positions=z)
    geo = series_geometry(group_by_series(tmp_path / "s")[uid])
    assert geo.missing_slices == 1 and "coupes_manquantes:1" in geo.issues


def test_irregular_spacing_and_duplicates_detected(tmp_path, ct_volume):
    uid, _ = write_ct_series(tmp_path / "a", ct_volume, z_positions=[0, 2.5, 5, 7.0, 9.5, 12])
    assert "espacement_irregulier" in series_geometry(group_by_series(tmp_path / "a")[uid]).issues
    uid, _ = write_ct_series(tmp_path / "b", ct_volume, z_positions=[0, 2.5, 2.5, 5, 7.5, 10])
    geo = series_geometry(group_by_series(tmp_path / "b")[uid])
    assert geo.duplicate_positions == 1
    # La conversion garde une seule coupe par position.
    assert load_series(group_by_series(tmp_path / "b")[uid]).GetSize()[2] == 5


def test_gantry_tilt_detected(tmp_path, ct_volume):
    uid, _ = write_ct_series(tmp_path / "s", ct_volume, tilt_mm_per_slice=0.5)  # ~11°
    geo = series_geometry(group_by_series(tmp_path / "s")[uid])
    assert geo.tilt_deg > 5 and any(i.startswith("statif_incline") for i in geo.issues)


def test_non_dicom_files_ignored(tmp_path, ct_volume):
    uid, _ = write_ct_series(tmp_path / "s", ct_volume)
    (tmp_path / "s" / "LICENSE").write_text("CC BY 3.0")
    (tmp_path / "s" / "notes.xml").write_text("<x/>")
    assert len(group_by_series(tmp_path / "s")[uid]) == 6


def test_lidc_convert_series_writes_aligned_ras_volumes(tmp_path, ct_volume):
    from onco.data import lidc

    uid, z = write_ct_series(tmp_path / "s", ct_volume)
    headers = group_by_series(tmp_path / "s")[uid]
    mask = np.ones((2, 3, 2), bool)                       # (ligne, colonne, k) façon pylidc
    bbox = (slice(1, 3), slice(4, 7), slice(2, 4))
    row = lidc.convert_series(headers, tmp_path / "out", "C1", z, [(mask, bbox)])
    assert row["mask_status"] == "ok" and row["nodules_placed"] == 1 and row["nodule_voxels"] == 12
    imgs = {d: nib.load(str(tmp_path / "out" / d / "C1.nii.gz")) for d in ("images", "labels", "instances")}
    for im in imgs.values():
        assert "".join(nib.aff2axcodes(im.affine)) == "RAS"
        np.testing.assert_allclose(im.affine, imgs["images"].affine)
    ct = np.asarray(imgs["images"].dataobj)
    lab = np.asarray(imgs["labels"].dataobj)
    # Les voxels du masque portent exactement les valeurs du volume d'origine à (k, ligne, colonne).
    expected = sorted(ct_volume[2:4, 1:3, 4:7].ravel().tolist())
    assert sorted(ct[lab > 0].tolist()) == expected


def test_lidc_convert_series_reports_mismatched_z(tmp_path, ct_volume):
    from onco.data import lidc

    uid, z = write_ct_series(tmp_path / "s", ct_volume)
    mask = np.ones((1, 1, 1), bool)
    row = lidc.convert_series(group_by_series(tmp_path / "s")[uid], tmp_path / "out", "C2",
                              [v + 1.0 for v in z], [(mask, (slice(0, 1), slice(0, 1), slice(0, 1)))])
    assert row["mask_status"].startswith("masque_non_place") and row["nodule_voxels"] == 0
