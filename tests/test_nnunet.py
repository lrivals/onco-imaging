"""nnU-Net v2 (L7) : conversion BraTS relue, pli unique, prédictions évaluées par scripts/evaluate.py.

La partie nnU-Net (plan d'expérience, prétraitement, do_split du trainer) est sautée si nnunetv2 manque :
    PYTHONPATH=src .venv-nnunet/bin/python -m pytest tests/test_nnunet.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from onco import nnunet
from onco.data import brats
from test_brats import SHAPE, segmentation, sequence, write_case

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate  # noqa: E402

CASES = [  # (case_id, patient_id, split, rehaussement)
    ("BraTS-GLI-00001-000", "BraTS-GLI-00001", "train", 3),
    ("BraTS-GLI-00001-001", "BraTS-GLI-00001", "train", 3),
    ("BraTS2021_00002", "BraTS2021_00002", "train", 4),
    ("BraTS-GLI-00003-000", "BraTS-GLI-00003", "val", 3),
    ("BraTS-GLI-00004-000", "BraTS-GLI-00004", "test", 3),
    ("BraTS2021_00005", "BraTS2021_00005", "test_externe", 4),
]


@pytest.fixture
def brats_split(tmp_path, monkeypatch):
    """Six cas synthétiques (dont deux au format 2021) sous DATA_DIR, et leur split."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "raw" / "brats2021"
    for cid, _, _, enhancing in CASES:
        write_case(root / ("BraTS2021" if cid.startswith("BraTS2021") else "GLI"), cid, enhancing)
    split = pd.DataFrame(CASES, columns=["case_id", "patient_id", "split", "enh"]).drop(columns="enh")
    split.assign(stratum="all").to_csv(tmp_path / "split.csv", index=False)
    return tmp_path / "split.csv", root


def test_regions_give_labels_of_data_yaml():
    assert nnunet.nnunet_labels() == {"background": 0, "whole_tumor": [1, 2, 3], "tumor_core": [1, 3],
                                      "enhancing_tumor": [3]}
    assert nnunet.regions_class_order() == [2, 1, 3]
    assert nnunet.trainer_name() == "nnUNetTrainer" and nnunet.trainer_name(1) == "nnUNetTrainer_1epoch"
    assert nnunet.trainer_name(50) == "nnUNetTrainer_50epochs"
    with pytest.raises(ValueError):
        nnunet.trainer_name(3)


def test_convert_writes_nnunet_raw_layout(brats_split, tmp_path):
    split_file, root = brats_split
    summary = nnunet.convert(split_file, root, tmp_path / "raw")
    out = tmp_path / "raw" / nnunet.DATASET_NAME
    assert summary["imagesTr"] == 4 and summary["relabeled_2021"] == 1
    ds = json.loads((out / "dataset.json").read_text())
    assert ds["labels"] == nnunet.nnunet_labels() and ds["regions_class_order"] == [2, 1, 3]
    assert ds["channel_names"] == {"0": "FLAIR", "1": "T1", "2": "T1c", "3": "T2"}
    assert ds["numTraining"] == 4 and ds["file_ending"] == ".nii.gz"
    assert str(tmp_path) not in json.dumps(ds)  # pas de chemin local dans le dataset.json

    train = sorted(c for c, _, s, _ in CASES if s in ("train", "val"))
    assert sorted(p.name for p in (out / "labelsTr").iterdir()) == [f"{c}.nii.gz" for c in train]
    assert sorted(p.name for p in (out / "imagesTr").iterdir()) == [f"{c}_{i:04d}.nii.gz" for c in train
                                                                     for i in range(4)]
    assert sorted(p.name for p in (out / "imagesTs_test").iterdir()) == [
        f"BraTS-GLI-00004-000_{i:04d}.nii.gz" for i in range(4)]
    assert sorted(p.name for p in (out / "imagesTs_test_externe").iterdir()) == [
        f"BraTS2021_00005_{i:04d}.nii.gz" for i in range(4)]

    for c in range(4):  # canal c = séquence c de brats.CHANNELS, en lien symbolique, géométrie d'origine
        img = out / "imagesTr" / f"BraTS2021_00002_{c:04d}.nii.gz"
        assert img.is_symlink() and img.resolve() == Path(brats.case_files(root / "BraTS2021" / "BraTS2021_00002")
                                                          ["image"][c]).resolve()
        np.testing.assert_array_equal(np.asanyarray(nib.load(img).dataobj), sequence(c))
    lab_2023 = out / "labelsTr" / "BraTS-GLI-00001-000.nii.gz"
    lab_2021 = out / "labelsTr" / "BraTS2021_00002.nii.gz"
    assert lab_2023.is_symlink() and not lab_2021.is_symlink()
    np.testing.assert_array_equal(np.asanyarray(nib.load(lab_2021).dataobj), segmentation(3))
    np.testing.assert_allclose(nib.load(lab_2021).affine, nib.load(lab_2023).affine)

    nnunet.convert(split_file, root, tmp_path / "raw", copy=True)  # refait à neuf, en copies
    assert not any(p.is_symlink() for p in (out / "imagesTr").iterdir())
    assert len(list((out / "imagesTr").iterdir())) == 16


def test_splits_final_follows_csv_without_tests(brats_split, tmp_path):
    split_file, _ = brats_split
    fold = nnunet.splits_final(split_file)
    assert fold == [{"train": ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001", "BraTS2021_00002"],
                     "val": ["BraTS-GLI-00003-000"]}]
    with pytest.raises(FileNotFoundError, match="plan_and_preprocess"):
        nnunet.write_splits_final(split_file, tmp_path / "pre")
    (tmp_path / "pre" / nnunet.DATASET_NAME).mkdir(parents=True)
    path = nnunet.write_splits_final(split_file, tmp_path / "pre")
    assert json.loads(path.read_text()) == fold

    leak = pd.read_csv(split_file).assign(patient_id=lambda d: d["patient_id"].where(d["split"] != "val",
                                                                                     "BraTS-GLI-00001"))
    leak.to_csv(tmp_path / "leak.csv", index=False)
    with pytest.raises(ValueError, match="plusieurs splits"):
        nnunet.splits_final(tmp_path / "leak.csv")


def test_real_split_gives_one_fold_without_test_cases():
    split = pd.read_csv(ROOT / "data" / "splits" / "brats2021.csv")
    fold = nnunet.splits_final(ROOT / "data" / "splits" / "brats2021.csv")[0]
    assert (len(fold["train"]), len(fold["val"])) == ((split["split"] == "train").sum(), (split["split"] == "val").sum())
    held_out = set(split.loc[split["split"].isin(["test", "test_externe"]), "case_id"])
    assert not held_out & (set(fold["train"]) | set(fold["val"]))


def write_prediction(path: Path, image: Path, label: np.ndarray) -> None:
    """Prédiction au nom et dans la géométrie de l'image d'entrée, comme nnUNetv2_predict."""
    img = nib.load(image)
    nib.save(nib.Nifti1Image(label.astype(np.uint8), img.affine), str(path))


def test_nnunet_named_predictions_evaluated_like_p1(brats_split, tmp_path):
    split_file, _ = brats_split
    raw = tmp_path / "raw"
    nnunet.convert(split_file, brats_split[1], raw)
    pred = tmp_path / "pred"
    pred.mkdir()
    for cid, split, folder in [("BraTS-GLI-00004-000", "test", "imagesTs_test"),
                               ("BraTS2021_00005", "test_externe", "imagesTs_test_externe")]:
        assert nnunet.missing_predictions(pred, split_file, split) == [cid]
        write_prediction(pred / f"{cid}.nii.gz", raw / nnunet.DATASET_NAME / folder / f"{cid}_0000.nii.gz",
                         segmentation(3))  # vérité en labels 0-3 (le cas 2021 est codé 4 dans ses fichiers)
        assert nnunet.missing_predictions(pred, split_file, split) == []
        out = tmp_path / "eval" / split
        assert evaluate.main(["run", "--dataset", "brats2021", "--split", split, "--pred-dir", str(pred),
                              "--out", str(out), "--split-file", str(split_file), "--n-boot", "50"]) == 0
        row = pd.read_csv(out / "per_case.csv").iloc[0]
        assert row["case_id"] == cid
        assert row["dice_moyen"] == pytest.approx(1.0) and row["WT_dice"] == pytest.approx(1.0)
    a = tmp_path / "eval" / "test" / "per_case.csv"
    assert evaluate.main(["compare", str(a), str(a), "--n-boot", "50"]) == 0


def test_notebook_is_up_to_date():
    sys.path.insert(0, str(ROOT / "tools"))
    import build_notebooks
    import nbformat

    current = nbformat.read(build_notebooks.OUT_NNUNET, as_version=4)
    assert [c.source for c in current.cells] == [c.source for c in build_notebooks.build_nnunet().cells], \
        "notebook à régénérer : .venv/bin/python tools/build_notebooks.py"


# --- nnU-Net installé (.venv-nnunet) ---------------------------------------------------------------------------


def _nnunet_cli(name: str, *args: str, env: dict) -> None:
    exe = Path(sys.executable).parent / name
    cmd = [str(exe)] if exe.is_file() else [name]
    subprocess.run([*cmd, *args], check=True, env=env, cwd=env["nnUNet_raw"])


@pytest.fixture
def nnunet_env(brats_split, tmp_path, monkeypatch):
    pytest.importorskip("nnunetv2")
    env_vars = nnunet.nnunet_env(tmp_path / "nnunet")
    for k, v in env_vars.items():
        Path(v).mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(k, v)
    split_file, root = brats_split
    nnunet.convert(split_file, root, env_vars["nnUNet_raw"])
    env = dict(os.environ, nnUNet_n_proc_DA="1", OMP_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    d = str(nnunet.DATASET_ID)
    _nnunet_cli("nnUNetv2_extract_fingerprint", "-d", d, "-np", "1", "--verify_dataset_integrity", env=env)
    _nnunet_cli("nnUNetv2_plan_experiment", "-d", d, env=env)
    _nnunet_cli("nnUNetv2_preprocess", "-d", d, "-c", nnunet.CONFIGURATION, "-np", "1", env=env)
    return split_file, env_vars


def test_nnunet_plans_preprocesses_and_uses_our_fold(nnunet_env, tmp_path):
    import torch
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    split_file, env_vars = nnunet_env
    pre = Path(env_vars["nnUNet_preprocessed"]) / nnunet.DATASET_NAME
    fold = nnunet.splits_final(split_file)[0]
    assert nnunet.preprocessed_cases(env_vars["nnUNet_preprocessed"]) == set(fold["train"]) | set(fold["val"])
    plans = load_json(pre / "nnUNetPlans.json")
    assert nnunet.CONFIGURATION in plans["configurations"]
    assert load_json(pre / "dataset.json")["regions_class_order"] == [2, 1, 3]
    fingerprint = load_json(pre / "dataset_fingerprint.json")
    assert len(fingerprint["spacings"]) == 4 and all(s == [1.0, 1.0, 1.0] for s in fingerprint["spacings"])

    plans["continue_training"] = False  # clé posée par nnUNetv2_train (run_training) en 2.9.2
    nnunet.write_splits_final(split_file, env_vars["nnUNet_preprocessed"])
    trainer = nnUNetTrainer(plans, nnunet.CONFIGURATION, 0, load_json(pre / "dataset.json"),
                            device=torch.device("cpu"))
    tr, val = trainer.do_split()
    assert sorted(tr) == fold["train"] and sorted(val) == fold["val"]
    assert trainer.label_manager.has_regions and trainer.label_manager.regions_class_order == [2, 1, 3]
    check_region_output_is_our_label_map(nnunet_env, tmp_path)


def check_region_output_is_our_label_map(nnunet_env, tmp_path):
    """Les régions WT, TC, ET de la vérité, repassées par le LabelManager et l'écriture NIfTI de nnU-Net, rendent
    la carte 0-3 de configs/data.yaml : Dice 1 par scripts/evaluate.py (même prétraitement : un seul plan)."""
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.utilities.label_handling.label_handling import LabelManager
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    split_file, env_vars = nnunet_env
    ds = load_json(Path(env_vars["nnUNet_raw"]) / nnunet.DATASET_NAME / "dataset.json")
    plans = load_json(Path(env_vars["nnUNet_preprocessed"]) / nnunet.DATASET_NAME / "nnUNetPlans.json")
    lm = LabelManager(ds["labels"], ds["regions_class_order"])
    io = PlansManager(plans).image_reader_writer_class()  # lecteur et écrivain de nnUNetv2_predict
    cid = "BraTS-GLI-00004-000"
    images = sorted((Path(env_vars["nnUNet_raw"]) / nnunet.DATASET_NAME / "imagesTs_test").glob(f"{cid}_*"))
    _, props = io.read_images([str(p) for p in images])
    gt, _ = io.read_seg(brats.case_files(Path(os.environ["DATA_DIR"]) / "raw" / "brats2021" / "GLI" / cid)["label"])
    probs = np.stack([np.isin(gt[0], r).astype(np.float32) for r in lm.foreground_regions])
    seg = lm.convert_probabilities_to_segmentation(probs)
    pred = tmp_path / "pred"
    pred.mkdir()
    io.write_seg(seg, str(pred / f"{cid}.nii.gz"), props)
    out = tmp_path / "eval"
    assert evaluate.main(["run", "--dataset", "brats2021", "--split", "test", "--pred-dir", str(pred),
                          "--out", str(out), "--split-file", str(split_file), "--n-boot", "50"]) == 0
    assert pd.read_csv(out / "per_case.csv").iloc[0]["dice_moyen"] == pytest.approx(1.0)
