"""Reprise d'entraînement (checkpoint) et notebook gabarit exécuté en local sur le jeu synthétique."""

import os
import shutil
import sys

import pytest
import torch

from onco.paths import ROOT, load_config
from onco.training.checkpoint import config_differences, load_checkpoint, save_checkpoint
from onco.training.loop import run


def test_checkpoint_roundtrip_restores_everything(tmp_path):
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    sched.step()
    save_checkpoint(tmp_path / "c.pt", model=model, optimizer=opt, scheduler=sched, epoch=3,
                    config={"a": 1}, history=[{"epoch": 3}], best=0.5, mlflow_run_id="r1")
    expected = torch.rand(1)  # tirage juste après la sauvegarde

    model2 = torch.nn.Linear(3, 2)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=0.1)
    sched2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=1, gamma=0.5)
    state = load_checkpoint(tmp_path / "c.pt", model=model2, optimizer=opt2, scheduler=sched2)
    assert state["epoch"] == 3 and state["best"] == 0.5 and state["mlflow_run_id"] == "r1"
    assert torch.equal(model.weight, model2.weight)
    assert sched2.get_last_lr() == sched.get_last_lr()
    assert opt2.state_dict()["state"][0]["step"] == opt.state_dict()["state"][0]["step"]
    assert torch.equal(torch.rand(1), expected)  # générateur aléatoire restauré
    assert not (tmp_path / "c.pt.tmp").exists()


def test_config_differences_ignores_epochs():
    a = {"run": "x", "train": {"epochs": 2, "lr": 1e-3}}
    assert config_differences(a, {"run": "y", "train": {"epochs": 10, "lr": 1e-3}}) == []
    assert config_differences(a, {"run": "x", "train": {"epochs": 2, "lr": 1e-2}}) == ["train.lr"]


@pytest.fixture
def synthetic_config(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    config = load_config("train_template")
    config["stop_after"] = 1
    return config


def test_run_stops_then_resumes(tmp_path, synthetic_config):
    out = tmp_path / "exp"
    s1 = run(synthetic_config, out_dir=out)
    assert s1["epochs_done"] == 1 and (out / "checkpoints" / "last.pt").is_file()
    s2 = run(synthetic_config, out_dir=out)
    assert s2["epochs_done"] == 2 and [h["epoch"] for h in s2["history"]] == [1, 2]
    assert s2["mlflow_run_id"] == s1["mlflow_run_id"]
    assert (out / "mlflow.db").is_file() and (out / "summary.json").is_file()
    changed = dict(synthetic_config, train=dict(synthetic_config["train"], lr=0.5))
    with pytest.raises(ValueError, match="config différente"):
        run(changed, out_dir=out)


def test_notebook_is_up_to_date():
    sys.path.insert(0, str(ROOT / "tools"))
    import build_notebooks
    import nbformat

    current = nbformat.read(build_notebooks.OUT, as_version=4)
    assert [c.source for c in current.cells] == [c.source for c in build_notebooks.build().cells], \
        "notebook à régénérer : .venv/bin/python tools/build_notebooks.py"


def test_notebook_runs_locally_and_resumes(tmp_path, monkeypatch):
    """Exécution locale du gabarit (jeu synthétique) : arrêt après 1 epoch, puis reprise."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    run_name = f"test-notebook-{os.getpid()}"
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ONCO_RUN", run_name)
    monkeypatch.setenv("ONCO_STOP_AFTER", "1")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    out = ROOT / "experiments" / run_name
    try:
        for expected in (1, 2):
            nb = nbformat.read(ROOT / "notebooks" / "colab_template.ipynb", as_version=4)
            nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                                    resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
            summary = (out / "summary.json").read_text()
            assert f'"epochs_done": {expected}' in summary
            assert (out / "eval" / "test" / "per_case.csv").is_file() == (expected == 2)  # test en fin de run
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_resume_with_more_epochs_follows_new_cosine(tmp_path, synthetic_config):
    """Allonger un run (EPOCHS plus grand à la reprise) : le cosinus suit le nouveau total,
    au lieu de remonter après l'ancien terme."""
    import math

    out = tmp_path / "exp"
    conf = dict(synthetic_config, stop_after=None, train=dict(synthetic_config["train"], epochs=1))
    run(conf, out_dir=out)
    longer = dict(conf, train=dict(conf["train"], epochs=3))
    s = run(longer, out_dir=out)
    lr0 = conf["train"]["lr"]
    expected = [lr0 * (1 + math.cos(math.pi * e / 3)) / 2 for e in (2, 3)]
    assert [h["lr"] for h in s["history"][1:]] == pytest.approx(expected, abs=1e-9)


def test_infer_evaluates_test_split_and_resumes(tmp_path, synthetic_config):
    """Inférence par fenêtre glissante sur le test synthétique, évaluée par onco.eval, temps et mémoire dans MLflow ;
    un cas effacé (session coupée) est le seul refait."""
    import mlflow
    import pandas as pd

    from onco.training.infer import infer

    out = tmp_path / "exp"
    conf = dict(synthetic_config, stop_after=None, train=dict(synthetic_config["train"], epochs=1))
    s = run(conf, out_dir=out)
    assert "ram_max_gb" in s["history"][0] and s["train_seconds_total"] > 0
    res = infer(conf, out_dir=out)
    assert list(res) == ["test"]  # pas de test_externe dans le jeu synthétique : ignoré
    folder = out / "eval" / "test"
    per_case = pd.read_csv(folder / "per_case.csv")
    assert len(per_case) == res["test"]["cases"] == res["test"]["test_infer_cases"] > 0
    assert {"sphere_dice", "sphere_hd95", "sphere_lesions", "sphere_fp", "calib_ece"} <= set(per_case.columns)
    for name in ("lesions.csv", "summary.csv", "summary.json", "calibration.npz"):
        assert (folder / name).is_file()
    first = sorted((folder / "cases").glob("*.json"))[0]
    first.unlink()
    again = infer(conf, out_dir=out)
    assert again["test"]["test_infer_cases"] == 1 and first.is_file()
    pd.testing.assert_frame_equal(pd.read_csv(folder / "per_case.csv"), per_case)
    mlflow.set_tracking_uri(f"sqlite:///{out / 'mlflow.db'}")
    metrics = mlflow.get_run(s["mlflow_run_id"]).data.metrics
    assert {"test_dice_sphere", "test_infer_seconds", "train_seconds_total", "ram_max_gb"} <= set(metrics)


def test_brats_unet_config_builds_a_4_channel_model():
    from onco.training.loop import build_model

    conf = load_config("brats_unet")
    assert conf["dataset"] == "brats2021" and conf["seeds"] == [0, 1, 2]
    assert conf["infer"]["splits"] == ["test", "test_externe"]
    model = build_model(conf, {"in_channels": 4, "out_channels": 4})
    with torch.no_grad():
        y = model(torch.zeros(1, 4, 32, 32, 32))
    assert y.shape == (1, 4, 32, 32, 32)


def test_non_contiguous_labels_refused(monkeypatch):
    """Labels 0, 1, 2, 4 (BraTS 2021 brut) : refus explicite plutôt qu'une erreur de one-hot dans MONAI."""
    from onco.training import loop

    conf = {"datasets": {"x": {"kind": "brats", "root": "raw/x", "modality": "MR",
                               "labels": {0: "fond", 1: "a", 2: "b", 4: "c"}}}}
    monkeypatch.setattr(loop, "load_config", lambda name: conf)
    with pytest.raises(ValueError, match="non contigus"):
        loop.dataset_files({"dataset": "x", "data": {}})


def test_brats_config_has_contiguous_2023_labels():
    conf = load_config("data")["datasets"]["brats2021"]
    assert conf["kind"] == "brats"
    assert {int(k): v for k, v in conf["labels"].items()} == {0: "fond", 1: "necrose", 2: "oedeme",
                                                              3: "tumeur_rehaussee"}
    assert conf["regions"] == {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}
