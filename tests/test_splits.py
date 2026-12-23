"""Splits par patient : aucun patient dans deux splits, ni dans les fichiers fixés de data/splits/."""

from pathlib import Path

import pandas as pd
import pytest

from onco.data.splits import (EXTERNAL, SPLITS, SplitLeakError, build_split, check_disjoint, check_no_leak,
                              load_split, save_split, split_counts)
from onco.paths import SPLITS_DIR, load_config

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _cases(n_patients=40, multi=(3, 7)):
    rows = []
    for p in range(n_patients):
        for s in range(2 if p in multi else 1):  # deux scanners pour quelques patients
            rows.append({"case_id": f"P{p:03d}_s{s}", "patient_id": f"P{p:03d}",
                         "stratum": "a" if p % 4 else "b"})
    return pd.DataFrame(rows)


def test_split_counts_sum_and_ratio():
    for n in (1, 2, 7, 131, 484, 1010):
        c = split_counts(n, RATIOS)
        assert sum(c.values()) == n
        assert abs(c["train"] - 0.7 * n) <= 1


def test_build_split_groups_patients_and_is_deterministic():
    cases = _cases()
    a = build_split(cases, RATIOS, seed=1)
    b = build_split(cases.sample(frac=1, random_state=3), RATIOS, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a.groupby("patient_id")["split"].nunique().max() == 1
    assert set(a["split"]) == set(SPLITS)
    # Strates : chaque strate est répartie dans les trois splits.
    for _, g in a.drop_duplicates("patient_id").groupby("stratum"):
        assert set(g["split"]) == set(SPLITS)


def test_seed_changes_assignment():
    cases = _cases()
    a = build_split(cases, RATIOS, seed=1).set_index("case_id")["split"]
    b = build_split(cases, RATIOS, seed=2).set_index("case_id")["split"]
    assert (a != b.loc[a.index]).any()


def test_check_no_leak_refuses_patient_in_two_splits():
    df = build_split(_cases(), RATIOS, seed=1)
    p = df["patient_id"].iloc[0]
    other = next(s for s in SPLITS if s != df["split"].iloc[0])
    leaked = pd.concat([df, pd.DataFrame([{"case_id": "extra", "patient_id": p, "split": other,
                                           "stratum": "a"}])])
    with pytest.raises(SplitLeakError, match="plusieurs splits"):
        check_no_leak(leaked)


def test_check_no_leak_refuses_unknown_split():
    with pytest.raises(SplitLeakError):
        check_no_leak(pd.DataFrame({"case_id": ["a"], "patient_id": ["p"], "split": ["dev"]}))



def test_load_split_refuses_empty_patient_id(tmp_path: Path):
    """Une cellule patient_id vide (lue comme "" par load_split) n'est pas un patient."""
    path = tmp_path / "s.csv"
    path.write_text("case_id,patient_id,split,stratum\na,,train,all\nb,,train,all\n")
    with pytest.raises(SplitLeakError, match="patient_id manquant"):
        load_split(path)

def test_check_disjoint_across_datasets():
    a = pd.DataFrame({"case_id": ["x"], "patient_id": ["MSD_1"], "split": ["train"]})
    b = pd.DataFrame({"case_id": ["y"], "patient_id": ["BRATS21_9"], "split": ["test"]})
    same = {("msd", "MSD_1"): "sujet-9", ("brats", "BRATS21_9"): "sujet-9"}
    with pytest.raises(SplitLeakError):
        check_disjoint({"msd": a, "brats": b}, same)
    check_disjoint({"msd": a, "brats": b.assign(split="train")}, same)


def test_save_and_load_roundtrip(tmp_path: Path):
    df = build_split(_cases(), RATIOS, seed=1)
    summary = save_split(df, tmp_path / "x.csv", seed=1)
    assert summary["patients"] == 40 and summary["cases"] == 42
    back = load_split(tmp_path / "x.csv")
    assert back["case_id"].tolist() == df["case_id"].tolist()


FIXED = sorted(SPLITS_DIR.glob("*.csv"))


@pytest.mark.parametrize("path", FIXED, ids=[p.stem for p in FIXED])
def test_fixed_splits_have_no_leak(path: Path):
    """Les splits versionnés : un patient dans un seul split, proportions 70/15/15 tenues (hors test_externe)."""
    df = load_split(path)  # appelle check_no_leak
    ratios = load_config("data")["splits"]["ratios"]
    inner = df[df["split"] != EXTERNAL]
    n = inner["patient_id"].nunique()
    per = inner.drop_duplicates("patient_id")["split"].value_counts()
    for s in SPLITS:
        assert abs(per.get(s, 0) - ratios[s] * n) <= max(2, 0.01 * n), (s, per.get(s, 0))
    assert not df["case_id"].duplicated().any()


def test_fixed_splits_exist():
    assert {p.stem for p in FIXED} >= {"msd_brain", "msd_liver", "lidc", "brats2021"}
