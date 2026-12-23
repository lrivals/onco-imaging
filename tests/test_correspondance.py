"""T19g : correspondance MSD Brain ↔ BraTS 2021 et split BraTS.

Deux parties : la méthode sur des données synthétiques (toujours), puis les fichiers versionnés de data/splits/
(split BraTS, table de correspondance, sujets). Ce qui demande les données brutes (centre de chaque cas) est
sauté si la table BraTS 2023 GLI n'est pas là.
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from onco.data import brats
from onco.data import correspondance as corr
from onco.data.splits import (EXTERNAL, SPLITS, SplitLeakError, assign_with_fixed, build_split_external,
                              check_disjoint, load_split, split_counts, split_digest)
from onco.paths import SPLITS_DIR, data_dir, load_config

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
# Empreinte du split BraTS fixé le 23/12 : un test qui échoue ici veut dire que le split a changé.
BRATS_SPLIT_DIGEST = "1b28ea7e29d5f8f6"


# --- Méthode, sur données synthétiques ----------------------------------------------------------------------


def test_signatures_do_not_depend_on_orientation(tmp_path: Path):
    """Un même volume écrit en LPS (comme BraTS) et en RAS (comme MSD) donne la même signature après réorientation."""
    rng = np.random.default_rng(0)
    ras = rng.normal(size=(16, 12, 8)).astype(np.float32)
    seg = (ras > 1.0).astype(np.uint8)
    lps_affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    lps_affine[:3, 3] = [15.0, 11.0, 0.0]
    # En LPS, les axes x et y sont inversés : le tableau est retourné sur ses deux premiers axes.
    nib.save(nib.Nifti1Image(ras, np.eye(4)), tmp_path / "ras.nii.gz")
    nib.save(nib.Nifti1Image(ras[::-1, ::-1].copy(), lps_affine), tmp_path / "lps.nii.gz")
    nib.save(nib.Nifti1Image(seg, np.eye(4)), tmp_path / "ras_seg.nii.gz")
    nib.save(nib.Nifti1Image(seg[::-1, ::-1].copy(), lps_affine), tmp_path / "lps_seg.nii.gz")
    a, b = (corr.image_signature(tmp_path / f, step=2) for f in ("ras.nii.gz", "lps.nii.gz"))
    assert corr.correlation_matrix(a[None], b[None])[0, 0] == pytest.approx(1.0, abs=1e-3)
    m1, m2 = (corr.mask_signature(tmp_path / f) for f in ("ras_seg.nii.gz", "lps_seg.nii.gz"))
    assert corr.dice_matrix(m1[None], m2[None])[0, 0] == 1.0
    # Sans réorientation, les deux tableaux ne coïncident pas.
    assert not np.array_equal(np.asarray(nib.load(tmp_path / "ras.nii.gz").dataobj),
                              np.asarray(nib.load(tmp_path / "lps.nii.gz").dataobj))


def test_dice_matrix_known_values():
    a = np.zeros((8, 8, 8), bool)
    a[:4] = True
    b = np.zeros_like(a)
    b[2:6] = True
    empty = np.zeros_like(a)
    sig = np.stack([np.packbits(m.ravel()) for m in (a, b, empty)])
    d = corr.dice_matrix(sig, sig)
    assert d[0, 0] == 1.0 and d[0, 1] == pytest.approx(0.5) and d[2, 2] == 1.0 and d[0, 2] == 0.0


def test_classify_thresholds():
    assert corr.classify(1.0, True) == "identique"
    assert corr.classify(0.9995, False) == "meme_examen"
    assert corr.classify(0.96, False) == "meme_patient"
    assert corr.classify(0.94, False) == "ambigu"
    assert corr.classify(0.5, False) == "absent"


def _toy():
    """3 cas MSD, 4 cas BraTS (P2 a deux examens). m1 = même examen que P1 ; m2 = autre examen de m1 ; m3 seul."""
    msd = ["m1", "m2", "m3"]
    br = ["P1-000", "P2-000", "P2-001", "P3-000"]
    patient = {"P1-000": "P1", "P2-000": "P2", "P2-001": "P2", "P3-000": "P3"}
    r_mb = np.array([[1.0, 0.80, 0.70, 0.60],
                     [0.90, 0.80, 0.70, 0.60],
                     [0.50, 0.94, 0.94, 0.20]])
    r_mm = np.array([[0.0, 0.97, 0.5], [0.97, 0.0, 0.5], [0.5, 0.5, 0.0]])
    return msd, br, patient, r_mb, r_mm


def test_link_table_and_subjects():
    msd, br, patient, r_mb, r_mm = _toy()
    split = {"m1": "train", "m2": "val", "m3": "test"}
    links, subject = corr.link_table(r_mb, r_mm, None, msd, br, patient, split)
    links = links.set_index("msd_case")
    assert links.loc["m1", "lien"] == "meme_examen" and links.loc["m1", "brats_patient"] == "P1"
    assert links.loc["m2", "lien"] == "absent" and links.loc["m2", "brats_patient"] == ""
    assert links.loc["m3", "lien"] == "ambigu"
    # Le second candidat est un autre patient (pas le second examen de P2).
    assert links.loc["m3", "brats_second"] == "P1-000"
    # m2 rejoint P1 par m1 (r MSD-MSD ≥ R_PATIENT) ; m3 reste seul.
    assert subject["msd:m1"] == subject["msd:m2"] == subject["brats:P1"]
    assert subject["msd:m3"] != subject["brats:P2"]
    # Sujet sur deux splits MSD (train, val) : à égalité, train l'emporte.
    assert corr.forced_splits(subject, split) == {"P1": "train"}
    table = corr.subject_table(subject, split)
    assert corr.subjects_from_table(table) == subject


def test_resolve_split_majority_then_order():
    split = {"a": "test", "b": "test", "c": "train", "d": "val"}
    assert corr.resolve_split(["a", "b", "c"], split) == "test"
    assert corr.resolve_split(["c", "d"], split) == "train"
    assert corr.resolve_split(["d", "a"], split) == "val"
    assert corr.resolve_split([], split) == ""


def test_assign_with_fixed_respects_fixed_and_totals():
    patients = [f"p{i:03d}" for i in range(100)]
    fixed = {f"p{i:03d}": "test" for i in range(10)} | {f"p{i:03d}": "train" for i in range(10, 40)}
    out = assign_with_fixed(patients, RATIOS, seed=3, fixed=fixed)
    assert all(out[p] == s for p, s in fixed.items())
    got = {s: sum(v == s for v in out.values()) for s in SPLITS}
    assert got == split_counts(100, RATIOS)
    assert out == assign_with_fixed(list(reversed(patients)), RATIOS, seed=3, fixed=fixed)
    # Split imposé trop plein : les libres vont ailleurs, la somme reste juste.
    over = {f"p{i:03d}": "test" for i in range(30)}
    out = assign_with_fixed(patients, RATIOS, seed=3, fixed=over)
    assert sum(v == "test" for v in out.values()) == 30 and len(out) == 100


def test_build_split_external_keeps_site_and_exams_together():
    rows = []
    for i in range(60):
        rows.append((f"BraTS-GLI-{i:05d}-000", f"BraTS-GLI-{i:05d}"))
        if i % 5 == 0:
            rows.append((f"BraTS-GLI-{i:05d}-001", f"BraTS-GLI-{i:05d}"))
    cases = pd.DataFrame(rows, columns=["case_id", "patient_id"])
    external = {f"BraTS-GLI-{i:05d}" for i in range(0, 60, 3)}
    fixed = {"BraTS-GLI-00001": "test", "BraTS-GLI-00002": "val"}
    df = build_split_external(cases, RATIOS, seed=1, external=external, fixed=fixed)
    per = df.groupby("patient_id")["split"].agg(set)
    assert all(len(s) == 1 for s in per)                                   # seconds examens avec le premier
    assert set(df.loc[df["split"] == EXTERNAL, "patient_id"]) == external  # centre externe entier
    assert per["BraTS-GLI-00001"] == {"test"} and per["BraTS-GLI-00002"] == {"val"}
    with pytest.raises(ValueError, match="externes et imposés"):
        build_split_external(cases, RATIOS, seed=1, external=external, fixed={"BraTS-GLI-00000": "train"})


def test_split_digest_sees_one_moved_case():
    df = pd.DataFrame({"case_id": ["a", "b"], "patient_id": ["p", "q"], "split": ["train", "test"]})
    assert split_digest(df) == split_digest(df.iloc[::-1])
    assert split_digest(df) != split_digest(df.assign(split=["train", "val"]))


# --- Fichiers versionnés -------------------------------------------------------------------------------------

BRATS = SPLITS_DIR / "brats2021.csv"
LINKS = SPLITS_DIR / "correspondance" / "msd_brain_brats2021.csv"
SUBJECTS = SPLITS_DIR / "correspondance" / "sujets.csv"


@pytest.fixture(scope="module")
def brats_split():
    return load_split(BRATS)


@pytest.fixture(scope="module")
def subjects():
    return corr.load_csv(SUBJECTS)


def test_brats_split_digest_is_frozen(brats_split):
    meta = json.loads(BRATS.with_suffix(".json").read_text())
    assert split_digest(brats_split) == meta["split_digest"] == BRATS_SPLIT_DIGEST


def test_brats_split_counts_and_ratios(brats_split):
    meta = json.loads(BRATS.with_suffix(".json").read_text())
    assert len(brats_split) == meta["cases"] and brats_split["patient_id"].nunique() == meta["patients"]
    inner = brats_split[brats_split["split"] != EXTERNAL].drop_duplicates("patient_id")
    ratios = load_config("data")["splits"]["ratios"]
    assert inner["split"].value_counts().to_dict() == split_counts(len(inner), ratios)
    # Strate centre_18 ⇔ test_externe.
    assert ((brats_split["stratum"] == "centre_18") == (brats_split["split"] == EXTERNAL)).all()


def test_brats_second_exams_with_first(brats_split):
    assert (brats_split["patient_id"] == brats_split["case_id"].map(brats.patient_id)).all()
    second = brats_split[~brats_split["case_id"].str.endswith("-000")]
    assert len(second) > 0
    split_of = brats_split.set_index("case_id")["split"]
    for case, pid, split in second[["case_id", "patient_id", "split"]].itertuples(index=False):
        assert split_of[f"{pid}-000"] == split, case


def test_no_msd_subject_in_two_brats_sets(brats_split, subjects):
    split_of_patient = brats_split.drop_duplicates("patient_id").set_index("patient_id")["split"]
    for row in subjects.itertuples(index=False):
        pats = row.brats_patients.split()
        assert len({split_of_patient[p] for p in pats}) <= 1, row.sujet
        assert all(split_of_patient[p] != EXTERNAL for p in pats), row.sujet


def test_brats_aligned_on_msd_split(brats_split, subjects):
    """check_disjoint sur les sujets d'un seul split MSD ; les autres suivent la règle de `resolve_split`."""
    msd = load_split(SPLITS_DIR / "msd_brain.csv")
    msd_split = msd.set_index("case_id")["split"].to_dict()
    one = subjects[subjects["msd_splits"].str.split().map(len) <= 1]
    same = corr.same_patient_map(corr.subjects_from_table(one))
    check_disjoint({"msd_brain": msd, "brats2021": brats_split}, same)
    split_of_patient = brats_split.drop_duplicates("patient_id").set_index("patient_id")["split"]
    multi = subjects[subjects["msd_splits"].str.split().map(len) > 1]
    for row in multi.itertuples(index=False):
        want = corr.resolve_split(row.msd_cases.split(), msd_split)
        assert all(split_of_patient[p] == want for p in row.brats_patients.split())
    meta = json.loads(LINKS.with_suffix(".json").read_text())
    assert sorted(multi["sujet"]) == sorted(meta["sujets_msd_dans_plusieurs_splits_liste"])
    # Le contrôle refuse bien un patient aligné qu'on déplacerait.
    row = one[one["n_brats"].astype(int) > 0].iloc[0]
    p = row.brats_patients.split()[0]
    moved = brats_split.copy()
    moved.loc[moved["patient_id"] == p, "split"] = next(s for s in SPLITS if s != split_of_patient[p])
    with pytest.raises(SplitLeakError):
        check_disjoint({"msd_brain": msd, "brats2021": moved}, same)


def test_correspondance_tables_are_consistent(brats_split, subjects):
    links = corr.load_csv(LINKS)
    meta = json.loads(LINKS.with_suffix(".json").read_text())
    msd = load_split(SPLITS_DIR / "msd_brain.csv")
    assert sorted(links["msd_case"]) == sorted(msd["case_id"])
    assert {k: int((links["lien"] == k).sum()) for k in corr.LIENS} == meta["liens"]
    kept = links["lien"].isin(corr.RETENUS)
    assert (links.loc[kept, "brats_patient"] != "").all() and (links.loc[~kept, "brats_patient"] == "").all()
    assert set(links.loc[kept, "brats_patient"]) <= set(brats_split["patient_id"])
    assert meta["calibrage"]["r_max_patients_differents"] < corr.R_PATIENT
    subj_of = corr.subjects_from_table(subjects)
    assert all(subj_of[corr.msd_node(c)] == s for c, s in zip(links["msd_case"], links["sujet"]))


def _sites() -> pd.Series | None:
    tables = sorted((data_dir() / "raw" / "brats2021").glob("*Mapping*.xlsx"))
    if not tables:
        return None
    t = pd.read_excel(tables[0])
    t = t[t["BraTS2023"].notna()]
    site = next(c for c in t.columns if c.startswith("Site No"))
    return t.set_index(t["BraTS2023"].astype(str))[site].astype(int)


def test_centre_18_whole_in_test_externe(brats_split):
    sites = _sites()
    if sites is None:
        pytest.skip("table BraTS 2023 GLI absente (données brutes)")
    s = brats_split.set_index("case_id")["split"]
    centre = set(sites[sites == 18].index)
    assert set(s[s == EXTERNAL].index) == centre
    assert s.loc[sorted(centre)].nunique() == 1
