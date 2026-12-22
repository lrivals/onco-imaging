"""Statistiques d'un cas sur des NIfTI synthétiques."""

import nibabel as nib
import numpy as np
import pandas as pd

from onco.data import stats


def _save(arr, path, zooms=(1.0, 1.0, 2.0)):
    nib.save(nib.Nifti1Image(arr, np.diag([*zooms, 1.0])), str(path))
    return path


def test_case_stats_ct_two_lesions(tmp_path):
    img = np.full((20, 20, 10), -1000, np.int16)
    lab = np.zeros((20, 20, 10), np.uint8)
    lab[2:12, 2:12, 2:6] = 1             # « foie » 400 voxels
    lab[3:5, 3:5, 3:4] = 2               # lésion 1 : 4 voxels
    lab[9:11, 9:11, 4:5] = 2             # lésion 2 : 4 voxels, séparée
    img[lab > 0] = 50
    row = stats.case_stats(_save(img, tmp_path / "i.nii.gz"), _save(lab, tmp_path / "l.nii.gz"),
                           {0: "fond", 1: "foie", 2: "tumeur"}, {"foie_et_tumeur": [1, 2], "tumeur": [2]})
    assert row["axcodes"] == "RAS" and (row["sx"], row["sz"]) == (1.0, 2.0)
    assert row["label2_voxels"] == 8 and row["label1_voxels"] == 392
    assert row["tumeur_lesions"] == 2
    assert np.isclose(row["tumeur_ml"], 8 * 2.0 / 1000)
    assert np.isclose(row["tumeur_largest_ml"], 4 * 2.0 / 1000)
    assert row["c0_p1"] == -1000 and row["unexpected_labels"] == ""


def test_case_stats_mri_4d_ignores_zero_background(tmp_path):
    img = np.zeros((8, 8, 8, 4), np.float32)
    img[2:6, 2:6, 2:6, :] = np.arange(1, 5)
    lab = np.zeros((8, 8, 8), np.uint8)
    lab[3, 3, 3] = 7
    row = stats.case_stats(_save(img, tmp_path / "i.nii.gz"), _save(lab, tmp_path / "l.nii.gz"),
                           {0: "fond", 1: "x"}, {"x": [1]})
    assert row["channels"] == 4 and row["c3_p50"] == 4.0
    assert row["unexpected_labels"] == "7" and row["x_lesions"] == 0


def test_table_and_describe():
    df = pd.DataFrame({"v": [1, 2, 3, 4], "split": ["train", "train", "val", "test"]})
    md = stats.table(df, {"v": "valeur"})
    assert "tous (n=4)" in md and "2.50 [1.75 ; 3.25] (1 ; 4)" in md and "train (n=2)" in md and "| valeur |" in md
    assert stats.describe(pd.Series([], dtype=float)) == "—"
