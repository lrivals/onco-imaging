"""Évaluation (L3) sur des masques synthétiques dont la réponse se calcule à la main."""

import sys

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from onco import eval as ev
from onco.paths import ROOT

BRATS = {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}
ONE = {"tumeur": [1]}


def vol(shape=(30, 30, 30)):
    return np.zeros(shape, np.int16)


def test_regions_from_brats_labels():
    lab = np.array([0, 1, 2, 3])
    m = ev.region_masks(lab, BRATS)
    assert m["WT"].tolist() == [False, True, True, True]
    assert m["TC"].tolist() == [False, True, False, True]
    assert m["ET"].tolist() == [False, False, False, True]


def test_dice_of_half_covered_cube():
    gt, pred = vol(), vol()
    gt[5:9, 5:9, 5:9] = 1      # 64 voxels
    pred[5:9, 5:9, 5:7] = 1    # 32 voxels, tous dans la vérité
    row, _ = ev.evaluate_case(pred, gt, ONE, (1, 1, 1))
    assert row["tumeur_dice"] == pytest.approx(2 * 32 / 96)
    assert row["tumeur_vide"] == ""


def test_hd95_uses_spacing():
    gt, pred = vol(), vol()
    gt[5, :, :] = 1            # deux plaques d'un voxel d'épaisseur, distantes de 3 voxels en x
    pred[8, :, :] = 1
    row, _ = ev.evaluate_case(pred, gt, ONE, (1.5, 1.0, 1.0))
    assert row["tumeur_hd95"] == pytest.approx(4.5)
    assert row["tumeur_dice"] == 0.0


def test_empty_case_rule():
    empty = vol()
    tumour = vol()
    tumour[10:14, 10:14, 10:14] = 1
    both, _ = ev.evaluate_case(empty, empty, ONE, (1, 1, 1))
    assert (both["tumeur_dice"], both["tumeur_hd95"], both["tumeur_vide"]) == (1.0, 0.0, "les_deux")
    assert both["tumeur_fp"] == 0 and both["tumeur_lesions"] == 0
    fp_only, _ = ev.evaluate_case(tumour, empty, ONE, (1, 1, 1))
    assert (fp_only["tumeur_dice"], fp_only["tumeur_hd95"], fp_only["tumeur_vide"]) == (0.0, ev.HD95_ONE_EMPTY,
                                                                                       "verite")
    assert fp_only["tumeur_fp"] == 1
    missed, les = ev.evaluate_case(empty, tumour, ONE, (1, 1, 1))
    assert (missed["tumeur_dice"], missed["tumeur_vide"]) == (0.0, "prediction")
    assert missed["tumeur_lesions"] == 1 and missed["tumeur_detectees"] == 0 and not les[0]["detectee"]


def test_missed_lesion_and_false_positive():
    gt, pred = vol(), vol()
    gt[2:7, 2:7, 2:7] = 1      # grande lésion, 125 voxels : trouvée
    gt[20:23, 20:23, 20:23] = 1  # petite lésion, 27 voxels : manquée
    gt[12, 12, 12] = 1         # 1 voxel : sous le seuil de 10 voxels, pas une lésion
    pred[2:7, 2:7, 2:7] = 1
    pred[12, 25:28, 2:4] = 1   # composante prédite qui ne touche rien : faux positif
    pred[11:14, 11:14, 11:14] = 1  # touche le voxel isolé de la vérité : pas un faux positif
    row, lesions = ev.evaluate_case(pred, gt, ONE, (1, 1, 1), "c1")
    assert row["tumeur_lesions"] == 2 and row["tumeur_detectees"] == 1 and row["tumeur_fp"] == 1
    assert sorted((r["voxels"], r["detectee"]) for r in lesions) == [(27, False), (125, True)]
    assert all(r["classe"] == "lt1ml" for r in lesions)


def test_detection_threshold_is_ten_percent_of_volume():
    gt = vol()
    gt[5:15, 5:15, 5] = 1      # 100 voxels (plaque connexe)
    for covered, expected in ((10, True), (9, False)):
        pred = vol()
        pred[5:15, 5, 5][:covered] = 1
        _, lesions = ev.evaluate_case(pred, gt, ONE, (1, 1, 1))
        assert lesions[0]["couverture"] == pytest.approx(covered / 100) and lesions[0]["detectee"] is expected


def test_volume_classes_use_spacing():
    gt = vol()
    gt[2:7, 2:7, 2:7] = 1      # 125 voxels × 8 mm³ = 1 mL : classe 1-10 mL (borne basse incluse)
    gt[15:28, 15:28, 15:28] = 1  # 2 197 voxels × 8 mm³ = 17,6 mL : > 10 mL
    row, lesions = ev.evaluate_case(gt.copy(), gt, ONE, (2, 2, 2))
    assert sorted(r["classe"] for r in lesions) == ["1a10ml", "gt10ml"]
    assert row["tumeur_lesions_1a10ml"] == row["tumeur_detectees_1a10ml"] == 1
    assert row["tumeur_gt_ml"] == pytest.approx((125 + 2197) * 8 / 1000)


def test_bootstrap_intervals():
    est, lo, hi = ev.bootstrap_mean([0.8] * 20)
    assert est == lo == hi == pytest.approx(0.8)
    est, lo, hi = ev.bootstrap_mean(np.linspace(0, 1, 101), seed=1)
    assert est == pytest.approx(0.5) and lo < 0.5 < hi and hi - lo < 0.25
    assert ev.bootstrap_ratio([1, 0, 2], [2, 1, 2])[0] == pytest.approx(3 / 5)
    assert np.isnan(ev.bootstrap_ratio([0, 0], [0, 0])[0])


def test_paired_bootstrap_detects_a_constant_gain_only():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"case_id": [f"c{i}" for i in range(40)], "dice_moyen": rng.uniform(0.6, 0.9, 40)})
    gain = a.assign(dice_moyen=a["dice_moyen"] + 0.02).iloc[::-1]  # ordre différent : appariement par case_id
    r = ev.paired_bootstrap(a, gain, "dice_moyen")
    assert r["n"] == 40 and r["ecart"] == pytest.approx(0.02) and r["demontre"]
    noise = a.assign(dice_moyen=a["dice_moyen"] + rng.normal(0, 0.05, 40) - 0.0)
    noise["dice_moyen"] += -noise["dice_moyen"].sub(a["dice_moyen"]).mean()  # écart moyen exactement nul
    r = ev.paired_bootstrap(a, noise, "dice_moyen")
    assert r["ecart"] == pytest.approx(0, abs=1e-12) and not r["demontre"]


def test_calibration_histograms():
    cal = ev.Calibration(n_bins=15)
    probs = np.zeros((2, 10))
    probs[1], probs[0] = 0.8, 0.2
    calibrated = cal.add("a", probs, np.array([1] * 8 + [0] * 2))  # confiance 0,8, justesse 0,8
    assert calibrated["ece"] == pytest.approx(0) and calibrated["brier"] == pytest.approx(0.32)
    over = cal.add("b", probs, np.array([1] * 5 + [0] * 5))  # confiance 0,8, justesse 0,5
    assert over["ece"] == pytest.approx(0.3)
    assert ev.Calibration.metrics(cal.total())["ece"] == pytest.approx(0.15)
    sure = cal.add("c", np.stack([np.zeros(4), np.ones(4)]), np.ones(4, int))
    assert sure["ece"] == pytest.approx(0) and sure["brier"] == pytest.approx(0)
    boot = cal.bootstrap(n_boot=200)
    assert boot["ece"][1] <= boot["ece"][0] <= boot["ece"][2]


def test_calibration_region_is_dilated_bounding_box():
    gt, pred = np.zeros((40, 40, 40), bool), np.zeros((40, 40, 40), bool)
    gt[15:18, 15:18, 15:18] = True
    pred[20, 20, 20] = True
    box = ev.calibration_region(gt, pred, margin=10)
    assert box.sum() == (21 + 10 - 5) * (21 + 10 - 5) * (21 + 10 - 5)  # de 5 à 30 inclus sur chaque axe
    assert not ev.calibration_region(gt & False, pred & False).any()
    edge = np.zeros((40, 40, 40), bool)
    edge[0, 0, 0] = True
    assert ev.calibration_region(edge, edge, margin=10).sum() == 11 ** 3  # bornée au volume


def test_report_files_and_cli(tmp_path, monkeypatch):
    """evaluate.py run sur le jeu synthétique (prédiction = vérité), puis compare."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate
    from onco.training.loop import dataset_files

    files, _ = dataset_files({"dataset": "synthetic", "data": {}})
    perfect, worse = tmp_path / "perfect", tmp_path / "worse"
    perfect.mkdir()
    worse.mkdir()
    for c in files["test"]:
        img = nib.load(c["label"])
        nib.save(img, perfect / f"{c['case_id']}.nii.gz")
        nib.save(nib.Nifti1Image(np.zeros(img.shape, np.uint8), img.affine), worse / f"{c['case_id']}.nii.gz")
    for name, pred in (("a", perfect), ("b", worse)):
        assert evaluate.main(["run", "--dataset", "synthetic", "--split", "test", "--pred-dir", str(pred),
                              "--out", str(tmp_path / name), "--n-boot", "100"]) == 0
    per_case = pd.read_csv(tmp_path / "a" / "per_case.csv")
    assert len(per_case) == len(files["test"]) and (per_case["sphere_dice"] == 1).all()
    summary = pd.read_csv(tmp_path / "a" / "summary.csv")
    assert {"metrique", "region", "sous_groupe", "n", "valeur", "ic_bas", "ic_haut"} <= set(summary.columns)
    assert (tmp_path / "a" / "lesions.csv").is_file() and (tmp_path / "a" / "summary.json").is_file()
    out = tmp_path / "cmp.csv"
    evaluate.main(["compare", str(tmp_path / "a" / "per_case.csv"), str(tmp_path / "b" / "per_case.csv"),
                   "--columns", "dice_moyen", "--out", str(out), "--n-boot", "100"])
    cmp = pd.read_csv(out)
    assert cmp.loc[0, "ecart"] == pytest.approx(-1.0) and bool(cmp.loc[0, "demontre"])
    (perfect / f"{files['test'][0]['case_id']}.nii.gz").unlink()
    with pytest.raises(SystemExit, match="absentes"):
        evaluate.main(["run", "--dataset", "synthetic", "--split", "test", "--pred-dir", str(perfect),
                       "--out", str(tmp_path / "c")])
