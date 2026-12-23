"""Inférence par fenêtre glissante sur les splits de test, évaluée par onco.eval (lot L4).

    from onco.training.infer import infer
    infer(config, out_dir=experiments/<run>)        # splits de config["infer"]["splits"]

Pour chaque split présent (`test`, `test_externe`) : chargement du checkpoint choisi (`best.pt` par défaut, sinon
`last.pt`), probabilités par `sliding_window_inference` sur le volume entier en RAS, classe = argmax, puis
`onco.eval.evaluate_case` (Dice, HD95, lésions, faux positifs) et `onco.eval.Calibration` (histogrammes sur la boîte
englobante). Les probabilités ne sont jamais stockées.

Reprise : chaque cas évalué est écrit dans `eval/<split>/cases/<case_id>.json` ; une session coupée reprend au
premier cas manquant. Le dossier porte l'epoch du checkpoint (`eval/<split>/checkpoint.json`) : un autre
checkpoint passe dans un dossier neuf (`eval/<split>-e<epoch>`), sans rien écraser.

Sorties par split : per_case.csv, lesions.csv, summary.csv, summary.json, calibration.npz ; métriques
`<split>_<métrique>_<région>`, temps et mémoire dans le run MLflow de l'entraînement.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from onco import eval as ev
from onco.training.checkpoint import BEST, LAST, load_checkpoint
from onco.training.loop import EXPERIMENTS, build_model, dataset_files, peak_memory, transforms

DEFAULTS = {"splits": ["test", "test_externe"], "checkpoint": BEST, "overlap": 0.5, "sw_batch_size": 2,
            "mode": "gaussian", "save_predictions": False, "n_boot": ev.N_BOOT}


def _ras_geometry(label_path: str) -> tuple[np.ndarray, tuple[float, ...]]:
    """Affine et espacement du label réorienté en RAS (même repère que `Orientationd` de la boucle)."""
    img = nib.as_closest_canonical(nib.load(label_path))
    return img.affine, tuple(float(z) for z in img.header.get_zooms()[:3])


def _eval_dir(out: Path, split: str, epoch: int, ckpt: str) -> Path:
    tag = {"epoch": epoch, "checkpoint": ckpt}
    for d in [out / "eval" / split, out / "eval" / f"{split}-{Path(ckpt).stem}-e{epoch}"]:
        meta = d / "checkpoint.json"
        if not meta.is_file():
            d.mkdir(parents=True, exist_ok=True)
            meta.write_text(json.dumps(tag) + "\n")
            return d
        if json.loads(meta.read_text()) == tag:
            return d
    raise RuntimeError(f"{out / 'eval'} : déjà évalué avec d'autres checkpoints ; déplacer l'ancien dossier")


def infer(config: dict, out_dir: Path | None = None, splits=None, mlflow_uri: str | None = None) -> dict:
    """Prédit et évalue chaque split demandé ; renvoie {split: résumé} (splits absents : ignorés)."""
    import mlflow
    from monai.inferers import sliding_window_inference

    out = Path(out_dir) if out_dir else EXPERIMENTS / config["run"]
    conf = {**DEFAULTS, **(config.get("infer") or {})}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config["train"].get("amp")) and device.type == "cuda"
    files, info = dataset_files(config)
    ckpt = out / "checkpoints" / conf["checkpoint"]
    if not ckpt.is_file():
        ckpt = out / "checkpoints" / LAST
    model = build_model(config, info).to(device)
    state = load_checkpoint(ckpt, model=model, map_location=device, restore_rng=False)
    model.eval()
    load = transforms(config, info, train=False)
    regions = info["regions"]
    results = {}
    for split in splits or conf["splits"]:
        if not files.get(split):
            print(f"inférence : pas de cas pour {split}, ignoré", flush=True)
            continue
        folder = _eval_dir(out, split, state["epoch"], ckpt.name)
        cases_dir = folder / "cases"
        cases_dir.mkdir(exist_ok=True)
        t0, done = time.time(), 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for case in files[split]:
            cid = case["case_id"]
            if (cases_dir / f"{cid}.json").is_file():
                continue
            data = load(case)
            x = data["image"].unsqueeze(0).to(device)
            with torch.no_grad(), torch.autocast(device.type, enabled=use_amp):
                logits = sliding_window_inference(x, config["data"]["patch"], conf["sw_batch_size"], model,
                                                  overlap=conf["overlap"], mode=conf["mode"])
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
            pred = probs.argmax(axis=0).astype(np.int16)
            gt = np.asarray(data["label"])[0].astype(np.int16)
            affine, spacing = _ras_geometry(case["label"])
            if gt.shape != pred.shape or gt.shape != nib.as_closest_canonical(nib.load(case["label"])).shape[:3]:
                raise ValueError(f"{cid} : formes incohérentes (prédiction {pred.shape}, vérité {gt.shape})")
            row, lesions = ev.evaluate_case(pred, gt, regions, spacing, cid)
            cal = ev.Calibration()
            row.update({f"calib_{k}": v for k, v in
                        cal.add(cid, probs, gt, ev.calibration_region(gt > 0, pred > 0)).items()})
            if conf["save_predictions"]:
                (folder / "predictions").mkdir(exist_ok=True)
                nib.save(nib.Nifti1Image(pred.astype(np.uint8), affine), str(folder / "predictions" / f"{cid}.nii.gz"))
            tmp = cases_dir / f"{cid}.json.tmp"
            tmp.write_text(json.dumps({"row": row, "lesions": lesions, "hist": cal.cases[cid].tolist()}))
            tmp.replace(cases_dir / f"{cid}.json")
            done += 1
            print(f"{split} {cid} : dice moyen {row['dice_moyen']:.3f}", flush=True)
        rows, lesion_rows, cal = [], [], ev.Calibration()
        for case in files[split]:
            saved = json.loads((cases_dir / f"{case['case_id']}.json").read_text())
            rows.append(saved["row"])
            lesion_rows += saved["lesions"]
            cal.cases[case["case_id"]] = np.array(saved["hist"])
        seconds = time.time() - t0
        doc = ev.write_report(folder, rows, lesion_rows, list(regions), cal, n_boot=conf["n_boot"],
                              dataset=config["dataset"], split=split, run=config["run"], checkpoint=ckpt.name,
                              epoch=state["epoch"], seconds_this_session=round(seconds, 1),
                              cases_this_session=done, device=device.type)
        metrics = {f"{split}_{r['metrique']}_{r['region']}": r["valeur"] for r in doc["summary"]
                   if r["sous_groupe"] in ("tous", "toutes") and r["valeur"] is not None}
        metrics.update({f"{split}_infer_seconds": seconds, f"{split}_infer_cases": done,
                        **{f"{split}_infer_{k}": v for k, v in peak_memory(device).items()}})
        if state.get("mlflow_run_id"):
            mlflow.set_tracking_uri(mlflow_uri or f"sqlite:///{out / 'mlflow.db'}")
            with mlflow.start_run(run_id=state["mlflow_run_id"]):
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        results[split] = {"folder": str(folder), "cases": len(rows), **metrics}
        print(json.dumps({k: v for k, v in results[split].items() if "dice" in k or k == "cases"},
                         ensure_ascii=False), flush=True)
    return results
