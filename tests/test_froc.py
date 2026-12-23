"""FROC LIDC (L9) sur des géométries synthétiques dont la réponse se calcule à la main."""

import json
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from onco import froc
from onco.paths import ROOT

SHAPE = (40, 40, 8)


def box(i: int, depth: int = 3) -> tuple[slice, slice, slice]:
    """Cube 3×3×depth de l'emplacement i ; deux emplacements sont séparés de 3 voxels (pas de contact en 26)."""
    x, y = 2 + 6 * (i % 6), 2 + 6 * (i // 6)
    return slice(x, x + 3), slice(y, y + 3), slice(2, 2 + depth)


def volumes(nodules, cands):
    """nodules : [(emplacement, n_readers, diamètre)] ; cands : [(emplacement ou slices, score)]."""
    inst, prob = np.zeros(SHAPE, np.int64), np.zeros(SHAPE, np.float32)
    for n, (slot, _, _) in enumerate(nodules):
        inst[box(slot) if isinstance(slot, int) else slot] = n + 1
    for slot, score in cands:
        prob[box(slot) if isinstance(slot, int) else slot] = score
    return prob, inst


def scan(cid, nodules, cands):
    prob, inst = volumes(nodules, cands)
    return froc.scan_candidates(prob, inst, list(range(len(nodules))), [r for _, r, _ in nodules],
                                [d for _, _, d in nodules], cid)


def test_detection_needs_ten_percent_of_volume():
    plate = (slice(5, 15), slice(5, 15), slice(4, 5))  # 100 voxels
    for covered, expected in ((9, False), (10, True)):
        sc = scan("c", [(plate, 4, 8.0)], [((slice(5, 5 + covered), slice(5, 6), slice(4, 5)), 0.9)])
        s = froc.scan_froc(sc)
        assert bool(np.isfinite(s.det_score[0])) is expected
        assert list(s.cand_status) == ["nodule"]  # même non détecté, un candidat qui touche n'est pas un FP


def test_detection_score_accumulates_candidates_by_decreasing_score():
    # 100 voxels, deux candidats de 6 voxels : aucun ne suffit seul, les deux ensemble oui (score du second)
    assert froc.detection_score(np.array([0.9, 0.6]), np.array([6, 6]), 100) == pytest.approx(0.6)
    assert froc.detection_score(np.array([0.9, 0.6]), np.array([6, 3]), 100) == -np.inf
    assert froc.detection_score(np.array([0.6, 0.9]), np.array([10, 1]), 100) == pytest.approx(0.6)


def test_false_positive_and_ignored_nodules():
    sc = scan("c", [(0, 1, 5.0), (1, 3, 8.0), (2, 4, 8.0)], [(0, 0.9), (1, 0.8), (5, 0.7)])
    s = froc.scan_froc(sc, min_readers=2)
    assert list(s.status) == [froc.IGNORED_READERS, froc.REFERENCE, froc.REFERENCE]
    assert list(s.cand_status) == ["ignore", "nodule", "fp"]
    assert s.fp_scores.tolist() == pytest.approx([0.7])
    assert np.isfinite(s.det_score[1]) and s.det_score[2] == -np.inf
    strict = froc.scan_froc(sc, min_readers=2, ignored_as_fp=True)
    assert list(strict.cand_status) == ["fp", "nodule", "fp"]
    assert sorted(strict.fp_scores.tolist()) == pytest.approx([0.7, 0.9])


def test_small_nodule_is_neutral_even_with_option():
    tiny = (slice(2, 3), slice(2, 3), slice(2, 7))  # 5 voxels < MIN_LESION_VOXELS
    sc = scan("c", [(tiny, 4, 3.0)], [(0, 0.9)])
    for option in (False, True):
        s = froc.scan_froc(sc, ignored_as_fp=option)
        assert list(s.status) == [froc.IGNORED_SIZE] and list(s.cand_status) == ["ignore"]


def test_instances_without_nodule_are_refused():
    prob, inst = volumes([(0, 1, 5.0), (1, 1, 5.0)], [])
    with pytest.raises(ValueError, match="sans nodule"):
        froc.scan_candidates(prob, inst, [0], [1], [5.0], "c")


def three_scans():
    """Nodules détectés aux scores 0,9 ; 0,7 et 0,55, un nodule manqué ; FP 0,95 | 0,8 0,6 | 0,85 0,65 0,58 0,52."""
    a = scan("a", [(0, 4, 8.0)], [(0, 0.9), (1, 0.8), (2, 0.6)])
    b = scan("b", [(0, 4, 8.0), (1, 4, 8.0)], [(0, 0.7), (1, 0.55), (2, 0.95)])
    c = scan("c", [(0, 4, 8.0)], [(1, 0.85), (2, 0.65), (3, 0.58), (4, 0.52)])
    return [froc.scan_froc(s) for s in (a, b, c)]


def test_froc_points_on_three_scans():
    rep = froc.froc_report(three_scans(), n_boot=200)
    pts = rep["points"].set_index("fp_par_scan")
    # 3 scans, 7 FP : ≤ 1,5 FP → seuil 0,85 ; ≤ 3 → 0,65 ; ≤ 6 → 0,52 ; au-delà tout est gardé
    expected = {0.5: 0.25, 1.0: 0.5, 2.0: 0.75, 4.0: 0.75, 8.0: 0.75}
    for rate, sens in expected.items():
        assert pts.loc[rate, "sensibilite"] == pytest.approx(sens)
        assert pts.loc[rate, "ic_bas"] <= sens <= pts.loc[rate, "ic_haut"]
    assert pts.loc["moyenne", "sensibilite"] == pytest.approx(0.6)
    assert pts.loc[0.5, "seuil_score"] == pytest.approx(0.85) and pts.loc[8.0, "seuil_score"] == -np.inf
    assert rep["seuil_fonctionnement"] == pytest.approx(0.52) and rep["nodules"] == 4 and rep["faux_positifs"] == 7
    curve = froc.froc_curve(three_scans())
    at = lambda t: curve.iloc[int((curve["seuil"] - t).abs().argmin())]  # noqa: E731  (scores en float32)
    assert at(0.52)["fp_par_scan"] == pytest.approx(7 / 3) and at(0.52)["sensibilite"] == 0.75
    assert at(0.95)["fp_par_scan"] == pytest.approx(1 / 3) and at(0.95)["sensibilite"] == 0


def test_bootstrap_is_deterministic():
    r1, r2 = froc.froc_report(three_scans(), n_boot=300, seed=4), froc.froc_report(three_scans(), n_boot=300, seed=4)
    pd.testing.assert_frame_equal(r1["points"], r2["points"])
    r3 = froc.froc_report(three_scans(), n_boot=300, seed=5)
    assert not r1["points"][["ic_bas", "ic_haut"]].equals(r3["points"][["ic_bas", "ic_haut"]])


def test_sensitivity_by_diameter_class():
    assert [froc.diameter_class(d) for d in (5.9, 6.0, 10.0, 20.0)] == ["lt6mm", "6a10mm", "10a20mm", "gt20mm"]
    sc = scan("c", [(0, 4, 5.0), (1, 4, 6.0), (2, 4, 12.0), (3, 4, 25.0)], [(1, 0.9), (3, 0.9)])
    rep = froc.froc_report([froc.scan_froc(sc)], n_boot=50)
    d = rep["diametres"].set_index("classe")
    assert d["sensibilite"].tolist() == [0.0, 1.0, 0.0, 1.0] and d["nodules"].tolist() == [1, 1, 1, 1]


def test_dice_of_detected_nodules():
    part = (slice(2, 5), slice(2, 5), slice(2, 4))  # 18 des 27 voxels du nodule
    sc = scan("c", [(0, 4, 8.0), (1, 4, 8.0)], [(part, 0.9)])
    s = froc.scan_froc(sc)
    rep = froc.froc_report([s], n_boot=50)
    assert rep["dice"]["dice_moyen"] == pytest.approx(2 * 18 / (27 + 18)) and rep["dice"]["nodules_detectes"] == 1
    rows = froc.nodule_rows(s, rep["seuil_fonctionnement"])
    assert rows[0]["dice"] == pytest.approx(0.8) and rows[0]["couverture_max"] == pytest.approx(18 / 27)
    assert not rows[1]["detecte"] and np.isnan(rows[1]["dice"])


def test_paired_difference_between_truths_has_known_sign():
    scans = []
    for i in range(20):  # un nodule à 4 lecteurs détecté par scan ; un sur deux a aussi un nodule à 1 lecteur manqué
        nods = [(0, 4, 8.0)] + ([(1, 1, 4.0)] if i % 2 == 0 else [])
        scans.append(scan(f"s{i:02d}", nods, [(0, 0.9), (3, 0.6)]))
    k1, k3 = [froc.scan_froc(s, 1) for s in scans], [froc.scan_froc(s, 3) for s in scans]
    d = froc.paired_difference(k1, k3, n_boot=500)
    assert d["sensibilite_a"] == pytest.approx(20 / 30) and d["sensibilite_b"] == 1.0
    assert d["ecart"] == pytest.approx(1 / 3) and d["ic_bas"] > 0 and d["demontre"]
    assert froc.paired_difference(k3, k1, n_boot=500)["ecart"] == pytest.approx(-1 / 3)
    with pytest.raises(ValueError, match="mêmes scans"):
        froc.paired_difference(k1, k3[:-1], n_boot=10)


# ---------------------------------------------------------------- script de bout en bout

def write_case(proc, pred_dir, cid, nodules, cands, label_map=False):
    prob, inst = volumes(nodules, cands)
    affine = np.diag([0.7, 0.7, 2.5, 1.0])
    nib.save(nib.Nifti1Image(inst.astype(np.uint8), affine), proc / "instances" / f"{cid}.nii.gz")
    data = (prob >= 0.5).astype(np.uint8) if label_map else prob
    nib.save(nib.Nifti1Image(data, affine), pred_dir / f"{cid}.nii.gz")
    return [{"case_id": cid, "patient_id": cid[:4], "series_uid": "1.2", "nodule": n, "n_readers": r,
             "diameter_mm": d} for n, (_, r, d) in enumerate(nodules)]


@pytest.mark.parametrize("label_map", [False, True])
def test_evaluate_lidc_script(tmp_path, label_map):
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_lidc

    proc, pred = tmp_path / "processed", tmp_path / "pred"
    (proc / "instances").mkdir(parents=True)
    pred.mkdir()
    rows = write_case(proc, pred, "P001_a", [(0, 1, 4.0), (1, 4, 12.0)], [(1, 0.9), (4, 0.7)], label_map)
    rows += write_case(proc, pred, "P002_b", [(0, 3, 7.0)], [(0, 0.8)], label_map)
    rows += write_case(proc, pred, "P003_c", [(0, 2, 7.0)], [], label_map)  # écarté : pas de prédiction exigée
    (pred / "P003_c.nii.gz").unlink()
    pd.DataFrame(rows).to_csv(proc / "nodules.csv", index=False)
    pd.DataFrame([{"case_id": c, "mask_status": s, "error": ""} for c, s in
                  (("P001_a", "ok"), ("P002_b", "ok"), ("P003_c", "masque_non_place: écart"))]).to_csv(
        proc / "conversion.csv", index=False)
    split = tmp_path / "lidc.csv"
    pd.DataFrame([{"case_id": c, "patient_id": c[:4], "split": "test", "stratum": "nodule"}
                  for c in ("P001_a", "P002_b", "P003_c")]
                 + [{"case_id": "P009_z", "patient_id": "P009", "split": "train", "stratum": "nodule"}]).to_csv(
        split, index=False)
    out = tmp_path / "out"
    args = ["--pred-dir", str(pred), "--out", str(out), "--processed-dir", str(proc), "--split-file", str(split),
            "--n-boot", "50"]
    assert evaluate_lidc.main(args) == 0

    doc = json.loads((out / "summary.json").read_text())
    assert doc["cas_evalues"] == 2 and list(doc["cas_ecartes"]) == ["P003_c"]
    assert doc["entree"] == ("labels_0_1" if label_map else "probabilites")
    pts = pd.read_csv(out / "froc_points.csv")
    assert sorted(set(pts["min_lecteurs"])) == [1, 2, 3, 4] and len(pts) == 4 * 6
    two = pts[pts["fp_par_scan"] == "2.0"].set_index("min_lecteurs")["sensibilite"]
    # 1 FP (0,7) pour 2 scans : tout est gardé ; k = 1 : 2 nodules sur 3 détectés ; k = 3 : 2 sur 2 ; k = 4 : 1 sur 1
    assert two.loc[1] == pytest.approx(2 / 3) and two.loc[3] == 1.0 and two.loc[4] == 1.0
    diff = pd.read_csv(out / "ecart_apparie.csv").iloc[0]
    assert diff["ecart"] == pytest.approx(1 / 3) and diff["n_scans"] == 2
    nod = pd.read_csv(out / "nodules.csv")
    assert set(nod["case_id"]) == {"P001_a", "P002_b"} and len(nod) == 4 * 3
    cand = pd.read_csv(out / "candidats.csv")
    assert (cand.loc[cand["min_lecteurs"] == 1, "statut"] == "fp").sum() == 1
    for name in ("froc_courbe", "sensibilite_diametre", "dice"):
        assert (out / f"{name}.csv").is_file()

    (pred / "P002_b.nii.gz").unlink()
    with pytest.raises(SystemExit, match="absentes"):
        evaluate_lidc.main(args)
