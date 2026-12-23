"""Chargeur BraTS (L1) : cas synthétiques aux formats 2023 et 2021, écrits en LPS comme les vrais fichiers."""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from onco.data import brats
from onco.training.loop import dataset_files, transforms

SHAPE = (12, 10, 8)
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])  # affine des fichiers BraTS (aff2axcodes : L, P, S)
LPS[:3, 3] = [0.0, SHAPE[1] - 1.0, 0.0]


def sequence(channel: int) -> np.ndarray:
    """Séquence reconnaissable, motif différent par canal (la normalisation par canal efface un simple décalage)."""
    x, y, z = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    pattern = [100 * x + 10 * y + z, 100 * y + 10 * z + x, 100 * z + 10 * x + y, x * y * z][channel]
    return (1000 * (channel + 1) + pattern).astype(np.int16)


def normalized(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    return (a - a.mean()) / a.std()


def segmentation(enhancing: int) -> np.ndarray:
    seg = np.zeros(SHAPE, np.float32)  # les vraies segmentations sont en float32
    seg[2:6, 2:5, 2:4] = 2           # œdème
    seg[3:5, 3:4, 2:4] = 1           # nécrose
    seg[0, 0, 0] = enhancing         # rehaussement dans le coin (x=0, y=0) : se retrouve au bout en RAS
    return seg


def write_case(root, case_id, enhancing):
    folder = root / case_id
    folder.mkdir(parents=True)
    files = brats.case_files(folder)
    for c, path in enumerate(files["image"]):
        nib.save(nib.Nifti1Image(sequence(c), LPS), path)
    nib.save(nib.Nifti1Image(segmentation(enhancing), LPS), files["label"])


@pytest.fixture
def brats_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "raw" / "brats2021"
    write_case(root / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData", "BraTS-GLI-00001-000", 3)
    write_case(root / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData", "BraTS-GLI-00001-001", 3)
    write_case(root / "BraTS2021", "BraTS2021_00002", 4)
    split = pd.DataFrame({"case_id": ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001", "BraTS2021_00002"],
                          "patient_id": ["BraTS-GLI-00001", "BraTS-GLI-00001", "BraTS2021_00002"],
                          "split": ["train", "train", "test_externe"], "stratum": "all"})
    split.to_csv(tmp_path / "split.csv", index=False)
    return tmp_path / "split.csv"


def test_case_names():
    assert brats.case_version("BraTS-GLI-00008-001") == "2023"
    assert brats.patient_id("BraTS-GLI-00008-001") == "BraTS-GLI-00008"
    assert brats.case_version("BraTS2021_00495") == "2021"
    assert brats.patient_id("BraTS2021_00495") == "BraTS2021_00495"
    files = brats.case_files("/x/BraTS-GLI-00000-000")
    assert [f.rsplit("-", 1)[1] for f in files["image"]] == ["t2f.nii.gz", "t1n.nii.gz", "t1c.nii.gz",
                                                               "t2w.nii.gz"]
    with pytest.raises(ValueError):
        brats.case_version("BRATS_001")


def test_find_cases(brats_root):
    df = brats.find_cases(brats_root.parent / "data" / "raw" / "brats2021")
    assert df["case_id"].tolist() == ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001", "BraTS2021_00002"]
    assert df["version"].tolist() == ["2023", "2023", "2021"]
    assert df["patient_id"].nunique() == 2


def test_brats_case_read_in_ras_with_4_channels_and_contiguous_labels(brats_root):
    config = {"dataset": "brats2021", "data": {"split_file": str(brats_root)}}
    files, info = dataset_files(config)
    assert info["in_channels"] == 4 and info["out_channels"] == 4
    assert [len(files[s]) for s in ("train", "val", "test", "test_externe")] == [2, 0, 0, 1]
    assert info["label_map"] == {4: 3}

    load = transforms(config, info, train=False)  # IRM : normalisation par canal (voxels non nuls)
    for case, enhancing in ((files["train"][0], 3), (files["test_externe"][0], 4)):
        out = load(case)
        image, label = np.asarray(out["image"]), np.asarray(out["label"])
        assert image.shape == (4, *SHAPE) and label.shape == (1, *SHAPE)
        for c in range(4):  # LPS → RAS : x et y retournés, z inchangé ; canaux dans l'ordre FLAIR, T1, T1c, T2
            np.testing.assert_allclose(image[c], normalized(np.flip(sequence(c), (0, 1))), atol=1e-4)
        assert sorted(np.unique(label).astype(int)) == [0, 1, 2, 3]
        assert label[0, -1, -1, 0] == 3  # le rehaussement (3 en 2023, 4 en 2021) a suivi le retournement


def test_brats_without_split_says_what_to_do(brats_root):
    with pytest.raises(FileNotFoundError, match="T19g"):
        dataset_files({"dataset": "brats2021", "data": {"split_file": str(brats_root.parent / "absent.csv")}})


def test_external_split_is_accepted_and_kept_apart():
    from onco.data.splits import SplitLeakError, check_no_leak

    df = pd.DataFrame({"case_id": ["a", "b"], "patient_id": ["p", "q"], "split": ["train", "test_externe"]})
    check_no_leak(df)
    with pytest.raises(SplitLeakError):
        check_no_leak(df.assign(patient_id="p"))
