"""Index MSD et placement des masques de nodules LIDC (sans données réelles)."""

import numpy as np
import pytest

from onco.data import lidc, msd


def test_msd_training_cases():
    meta = {"numTraining": 2, "numTest": 1,
            "training": [{"image": "./imagesTr/BRATS_001.nii.gz", "label": "./labelsTr/BRATS_001.nii.gz"},
                         {"image": "./imagesTr/BRATS_010.nii.gz", "label": "./labelsTr/BRATS_010.nii.gz"}],
            "test": ["./imagesTs/BRATS_002.nii.gz"]}
    df = msd.training_cases(msd.read_index(meta))
    assert df["case_id"].tolist() == ["BRATS_001", "BRATS_010"]
    assert (df["case_id"] == df["patient_id"]).all()


def test_msd_mismatched_label_refused():
    meta = {"numTraining": 1, "numTest": 0, "test": [],
            "training": [{"image": "./imagesTr/liver_1.nii.gz", "label": "./labelsTr/liver_2.nii.gz"}]}
    with pytest.raises(ValueError):
        msd.training_cases(meta)


def test_lidc_case_id_stable_and_distinct():
    a = lidc.case_id("LIDC-IDRI-0132", "1.2.3")
    assert a == lidc.case_id("LIDC-IDRI-0132", "1.2.3")
    assert a != lidc.case_id("LIDC-IDRI-0132", "1.2.4") and a.startswith("LIDC-IDRI-0132_")


def test_place_nodules_matches_z_positions():
    # Volume converti : 5 coupes à z = 0, 2.5, ... ; le scan pylidc a les mêmes positions
    # mais une décimale de bruit. Le nodule occupe les coupes k = 1, 2 de pylidc.
    volume_z = [0, 2.5, 5, 7.5, 10]
    scan_z = [0.001, 2.499, 5.0, 7.5, 10.002]
    mask = np.zeros((2, 3, 2), bool)  # (i, j, k)
    mask[0, 0, 0] = mask[1, 2, 1] = True
    bbox = (slice(4, 6), slice(10, 13), slice(1, 3))
    out = lidc.place_nodules((5, 20, 20), volume_z, scan_z, [(mask, bbox)])
    assert out.dtype == np.uint8 and out.sum() == 2
    assert out[1, 4, 10] == 1 and out[2, 5, 12] == 1



def test_place_nodules_volume_z_decreasing():
    """Volume empilé dans l'ordre z décroissant (normale aux coupes vers les pieds) : chaque
    coupe pylidc va sur la coupe de même z, quel que soit le sens."""
    volume_z = [10, 7.5, 5, 2.5, 0]
    scan_z = [0.0, 2.5, 5.0, 7.5, 10.0]
    mask = np.zeros((1, 1, 2), bool)
    mask[0, 0, :] = True
    out = lidc.place_nodules((5, 4, 4), volume_z, scan_z, [(mask, (slice(0, 1), slice(0, 1), slice(0, 2)))])
    assert out[4, 0, 0] == 1 and out[3, 0, 0] == 1 and out.sum() == 2

def test_place_nodules_refuses_mismatched_slices():
    with pytest.raises(ValueError, match="sans coupe correspondante"):
        lidc.place_nodules((3, 4, 4), [0, 2.5, 5], [0, 1.25, 2.5], [])


def test_place_nodules_instances_do_not_overwrite():
    m = np.ones((2, 2, 1), bool)
    out = lidc.place_nodules((1, 4, 4), [0.0], [0.0], [(m, (slice(0, 2), slice(0, 2), slice(0, 1))),
                                                       (m, (slice(1, 3), slice(1, 3), slice(0, 1)))])
    assert out[0, 1, 1] == 1 and out[0, 2, 2] == 2


def test_pylidc_loads_with_numpy_compat():
    pl = lidc.load_pylidc()
    scan = pl.query(pl.Scan).filter(pl.Scan.patient_id == "LIDC-IDRI-0001").first()
    nodules = lidc.consensus_nodules(scan, pl)
    assert len(nodules) == 1 and nodules[0][0].any()
    assert np.isclose(np.median(np.diff(scan.slice_zvals)), 2.5)


def test_lidc_excluded_cases_dropped_from_training(tmp_path, monkeypatch):
    """Un cas dont les masques n'ont pas été placés (labels vides) n'entre pas dans
    l'entraînement : il passerait pour un scanner sans nodule."""
    import pandas as pd

    from onco.data.splits import build_split, save_split
    from onco.training import loop

    data, splits = tmp_path / "data", tmp_path / "splits"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setattr(loop, "SPLITS_DIR", splits)
    cases = [f"LIDC-IDRI-{i:04d}_abc" for i in range(1, 21)]
    df = build_split(pd.DataFrame({"case_id": cases, "patient_id": [c[:14] for c in cases]}),
                     {"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    save_split(df, splits / "lidc.csv")
    proc = data / "processed" / "lidc"
    for sub in ("images", "labels"):
        (proc / sub).mkdir(parents=True)
        for c in cases:
            (proc / sub / f"{c}.nii.gz").write_bytes(b"")
    bad = df.loc[df["split"] == "train", "case_id"].iloc[0]
    pd.DataFrame([{"case_id": c, "mask_status": "masque_non_place: écart" if c == bad else "ok", "error": ""}
                  for c in cases]).to_csv(proc / "conversion.csv", index=False)

    assert lidc.excluded_cases(proc) == {bad: "masque_non_place: écart"}
    files, _ = loop.dataset_files({"dataset": "lidc", "data": {}})
    kept = [f["case_id"] for fs in files.values() for f in fs]
    assert bad not in kept and len(kept) == len(cases) - 1
