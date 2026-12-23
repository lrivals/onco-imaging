"""Boucle d'entraînement du gabarit (3D U-Net MONAI), avec reprise et suivi MLflow.

Pensée pour Colab : tout ce qui sort va dans experiments/<run>/ (checkpoints, config,
historique, base MLflow sqlite), dossier que `drive_data.PeriodicSync` copie sur le Drive.
Relancer `run` avec la même config reprend après la dernière epoch terminée ; une config
différente (hors nombre d'epochs) est refusée : changer de nom de run.

Chaque epoch consigne dans MLflow sa durée et la mémoire maximale (GPU, RAM) ; le test par
fenêtre glissante et son évaluation sont dans onco.training.infer (configs/brats_unet.yaml pour
P1). Pas de rééchantillonnage : BraTS est déjà à 1 mm isotrope.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from onco.data import brats, lidc
from onco.data.splits import EXTERNAL, KNOWN_SPLITS, load_split
from onco.paths import ROOT, SPLITS_DIR, data_dir, load_config
from onco.training.checkpoint import BEST, LAST, config_differences, load_checkpoint, save_checkpoint
from onco.training.synthetic import make_synthetic

EXPERIMENTS = ROOT / "experiments"


def dataset_files(config: dict) -> tuple[dict[str, list[dict]], dict]:
    """Listes {image, label, case_id} par split, et la description du jeu (canaux, classes, régions).

    `image` est un chemin, ou une liste de chemins (BraTS : une séquence par canal, empilées au
    chargement). Le split vient de data/splits/<jeu>.csv, ou de `data.split_file` (essai local
    avant que le split du jeu soit fixé). Le split `test_externe` n'apparaît que s'il existe."""
    name = config["dataset"]
    index = None  # BraTS : chemins par cas (onco.data.brats.find_cases)
    if name == "synthetic":
        root = data_dir() / "synthetic"
        split = load_split(make_synthetic(root))
        img_dir, lab_dir = root / "images", root / "labels"
        info = {"modality": "synthetic", "in_channels": 1, "labels": {0: "fond", 1: "sphere"},
                "regions": {"sphere": [1]}}
    else:
        conf = load_config("data")["datasets"][name]
        values = sorted(int(k) for k in conf["labels"])
        if values != list(range(len(values))):  # one-hot sur len(labels) classes
            raise ValueError(f"{name} : labels {values} non contigus ; les renuméroter 0..{len(values) - 1} "
                             "avant l'entraînement")
        root = data_dir() / conf["root"]
        split_path = Path(config["data"].get("split_file") or SPLITS_DIR / f"{name}.csv")
        if not split_path.is_file():
            raise FileNotFoundError(f"{name} : split {split_path} absent (BraTS : T19g) ; "
                                    "data.split_file pour un essai sur un split provisoire")
        split = load_split(split_path)
        sub = ("imagesTr", "labelsTr") if conf["kind"] == "msd" else ("images", "labels")
        img_dir, lab_dir = root / sub[0], root / sub[1]
        info = {"modality": conf["modality"], "in_channels": 4 if name == "msd_brain" else 1,
                "labels": conf["labels"], "regions": conf.get("regions", {})}
        if conf["kind"] == "brats":  # un dossier par cas, 4 séquences empilées en 4 canaux
            index = brats.find_cases(root).set_index("case_id")
            unknown = sorted(set(split["case_id"]) - set(index.index))
            if unknown:
                raise FileNotFoundError(f"{name} : {len(unknown)} cas du split absents de {root} (ex. {unknown[0]})")
            info["in_channels"] = len(brats.CHANNELS)
            if (index["version"] == "2021").any():
                info["label_map"] = brats.LABEL_MAP_2021
        if conf["kind"] == "lidc":  # masques non placés : labels vides, à ne pas prendre pour des négatifs
            excluded = lidc.excluded_cases(root)
            if excluded:
                print(f"{name}: {len(excluded)} cas écartés (conversion.csv), ex. "
                      f"{next(iter(excluded.items()))}", flush=True)
                split = split[~split["case_id"].isin(excluded)]
    files = {}
    for s in KNOWN_SPLITS:
        cases = split.loc[split["split"] == s, "case_id"].tolist()
        if s == EXTERNAL and not cases:
            continue
        if config["data"].get("max_cases"):
            cases = cases[: config["data"]["max_cases"]]
        if index is not None:
            files[s] = [{"image": index.at[c, "image"], "label": index.at[c, "label"], "case_id": c}
                        for c in cases]
        else:
            files[s] = [{"image": str(img_dir / f"{c}.nii.gz"), "label": str(lab_dir / f"{c}.nii.gz"),
                         "case_id": c} for c in cases]
    paths = [p for fs in files.values() for f in fs
             for p in (f["image"] if isinstance(f["image"], list) else [f["image"]])]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images absentes (ex. {missing[0]}) : jeu non préparé ?")
    info["out_channels"] = len(info["labels"])
    return files, info


def transforms(config: dict, info: dict, train: bool):
    from monai import transforms as T

    keys = ["image", "label"]
    seq = [T.LoadImaged(keys, image_only=True), T.EnsureChannelFirstd(keys),
           T.Orientationd(keys, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S")))]
    if info.get("label_map"):  # BraTS 2021 : rehaussement 4 → 3 (classes contiguës)
        orig, target = zip(*sorted(info["label_map"].items()))
        seq.append(T.MapLabelValued("label", orig_labels=list(orig), target_labels=list(target)))
    window = config["data"].get("ct_window", {}).get(config["dataset"])
    if info["modality"] == "CT" and window:
        seq.append(T.ScaleIntensityRanged("image", a_min=window[0], a_max=window[1], b_min=0.0, b_max=1.0,
                                          clip=True))
    else:
        seq.append(T.NormalizeIntensityd("image", nonzero=info["modality"] == "MR", channel_wise=True))
    if train:
        patch = config["data"]["patch"]
        n = config["data"]["samples_per_volume"]
        seq += [T.SpatialPadd(keys, spatial_size=patch),
                T.RandCropByPosNegLabeld(keys, label_key="label", spatial_size=patch, pos=1, neg=1, num_samples=n),
                T.RandFlipd(keys, prob=0.5, spatial_axis=0)]
    seq.append(T.EnsureTyped(keys, track_meta=False))
    return T.Compose(seq)


def build_model(config: dict, info: dict):
    from monai.networks.nets import UNet

    m = config["model"]
    if m["name"] != "unet":
        raise ValueError(f"modèle inconnu : {m['name']}")
    return UNet(spatial_dims=3, in_channels=info["in_channels"], out_channels=info["out_channels"],
                channels=m["channels"], strides=m["strides"], num_res_units=m["num_res_units"])


def peak_memory(device) -> dict:
    """Mémoire maximale (Go) : GPU depuis le dernier `reset_peak_memory_stats`, RAM du processus depuis son début."""
    import resource

    out = {"ram_max_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)}  # Linux : Ko
    if torch.device(device).type == "cuda":
        out["gpu_mem_max_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    return out


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def _retarget_cosine(scheduler, t_max: int) -> None:
    """Change le terme d'un CosineAnnealingLR repris d'un checkpoint (la config ignore
    train.epochs) : le taux reprend la valeur exacte du cosinus sur `t_max` epochs."""
    scheduler.T_max = t_max
    e = scheduler.last_epoch
    for group, base in zip(scheduler.optimizer.param_groups, scheduler.base_lrs):
        group["lr"] = scheduler.eta_min + (base - scheduler.eta_min) * (1 + np.cos(np.pi * e / t_max)) / 2
    scheduler._last_lr = [g["lr"] for g in scheduler.optimizer.param_groups]


def run(config: dict, out_dir: Path | None = None, mlflow_uri: str | None = None) -> dict:
    """Entraîne (ou reprend) le run `config['run']` ; renvoie le résumé écrit dans summary.json."""
    import mlflow
    from monai.data import DataLoader, Dataset, decollate_batch
    from monai.inferers import sliding_window_inference
    from monai.losses import DiceCELoss
    from monai.metrics import DiceMetric
    from monai.transforms import AsDiscrete

    out = Path(out_dir) if out_dir else EXPERIMENTS / config["run"]
    ckpt_dir = out / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    train_conf = config["train"]
    _seed(train_conf["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(train_conf.get("amp")) and device.type == "cuda"

    files, info = dataset_files(config)
    train_ds = Dataset(files["train"], transforms(config, info, train=True))
    val_ds = Dataset(files["val"], transforms(config, info, train=False))
    nw = config["data"]["num_workers"]
    train_dl = DataLoader(train_ds, batch_size=train_conf["batch_size"], shuffle=True, num_workers=nw)
    val_dl = DataLoader(val_ds, batch_size=1, num_workers=nw)

    model = build_model(config, info).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_conf["lr"], weight_decay=train_conf["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_conf["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    dice = DiceMetric(include_background=False, reduction="mean_batch")
    n_cls = info["out_channels"]
    post_pred, post_lab = AsDiscrete(argmax=True, to_onehot=n_cls), AsDiscrete(to_onehot=n_cls)

    start, history, best, run_id = 0, [], None, None
    if (ckpt_dir / LAST).is_file():
        state = load_checkpoint(ckpt_dir / LAST, model=model, optimizer=optimizer, scheduler=scheduler,
                                scaler=scaler, map_location=device)
        diffs = config_differences(state["config"], config)
        if diffs:
            raise ValueError(f"config différente du checkpoint ({diffs}) : choisir un autre nom de run")
        start, history, best, run_id = state["epoch"], state["history"], state["best"], state["mlflow_run_id"]
        if scheduler.T_max != train_conf["epochs"]:  # run allongé ou raccourci : nouveau cosinus
            _retarget_cosine(scheduler, train_conf["epochs"])
        print(f"reprise après l'epoch {start} ({ckpt_dir / LAST})", flush=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))

    mlflow.set_tracking_uri(mlflow_uri or f"sqlite:///{out / 'mlflow.db'}")
    mlflow.set_experiment(config["dataset"])
    with mlflow.start_run(run_id=run_id, run_name=config["run"]) as mlrun:
        if run_id is None:
            mlflow.log_params({k: str(v) for k, v in _flat(config).items()})
            mlflow.set_tags({"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                             "torch": torch.__version__})
        run_id = mlrun.info.run_id
        session_t0 = time.time()
        epochs, stop_after = train_conf["epochs"], config.get("stop_after")
        done_this_session = 0
        for epoch in range(start, epochs):
            t0 = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            model.train()
            losses = []
            for batch in train_dl:
                x, y = batch["image"].to(device), batch["label"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=use_amp):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))
            scheduler.step()
            row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "lr": scheduler.get_last_lr()[0]}
            if val_dl and (epoch + 1) % train_conf["val_every"] == 0:
                model.eval()
                with torch.no_grad(), torch.autocast(device.type, enabled=use_amp):
                    for batch in val_dl:
                        x, y = batch["image"].to(device), batch["label"].to(device)
                        logits = sliding_window_inference(x, config["data"]["patch"], 2, model, overlap=0.25)
                        dice(y_pred=[post_pred(p) for p in decollate_batch(logits)],
                             y=[post_lab(t) for t in decollate_batch(y)])
                per_class = dice.aggregate().cpu().numpy().tolist()
                dice.reset()
                for k, v in zip(list(info["labels"].values())[1:], per_class):
                    row[f"val_dice_{k}"] = float(v)
                row["val_dice_mean"] = float(np.nanmean(per_class))
            row["seconds"] = round(time.time() - t0, 1)
            row.update(peak_memory(device))
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch + 1)
            is_best = "val_dice_mean" in row and (best is None or row["val_dice_mean"] > best)
            if is_best:
                best = row["val_dice_mean"]
            kwargs = dict(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch + 1,
                          config=config, history=history, best=best, mlflow_run_id=run_id)
            save_checkpoint(ckpt_dir / LAST, **kwargs)
            if is_best:
                save_checkpoint(ckpt_dir / BEST, **kwargs)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            done_this_session += 1
            if stop_after and done_this_session >= stop_after and epoch + 1 < epochs:
                print(f"arrêt demandé après {done_this_session} epoch(s) dans cette session", flush=True)
                break
        train_seconds = sum(h["seconds"] for h in history)
        mlflow.log_metrics({"train_seconds_total": train_seconds,
                            "session_seconds": round(time.time() - session_t0, 1)}, step=len(history))
    summary = {"run": config["run"], "dataset": config["dataset"], "epochs_done": len(history),
               "epochs": train_conf["epochs"], "best_val_dice_mean": best, "mlflow_run_id": run_id,
               "train_seconds_total": sum(h["seconds"] for h in history),
               "device": device.type, "cases": {k: len(v) for k, v in files.items()}, "history": history}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    return summary
