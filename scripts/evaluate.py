"""Évaluation de prédictions enregistrées (lot L3) : CSV par cas, lésions, résumé avec intervalles à 95 %.

    python scripts/evaluate.py run --dataset brats2021 --split test --pred-dir P --out O [--split-file F]
    python scripts/evaluate.py compare A/per_case.csv B/per_case.csv [--columns dice_moyen WT_dice] [--out C.csv]

`run` lit les prédictions `<pred-dir>/<case_id>.nii.gz` (cartes de labels dans la numérotation de configs/data.yaml)
et la vérité du split, toutes deux réorientées en RAS ; une prédiction manquante est une erreur, jamais un cas
sauté. Règles (cas vides, lésions, faux positifs, HD95) : onco.eval. L'inférence de onco.training.infer écrit les
mêmes fichiers sans passer par ce script. `compare` donne l'écart apparié B − A par bootstrap sur les cas communs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from onco import eval as ev
from onco.training.loop import dataset_files


def load_ras(path) -> tuple[np.ndarray, tuple[float, ...]]:
    img = nib.as_closest_canonical(nib.load(str(path)))
    return np.rint(np.asanyarray(img.dataobj)).astype(np.int16), tuple(float(z) for z in img.header.get_zooms()[:3])


def remap(label: np.ndarray, label_map: dict | None) -> np.ndarray:
    for orig, target in (label_map or {}).items():
        label = np.where(label == int(orig), int(target), label)
    return label


def run(args) -> int:
    config = {"dataset": args.dataset, "data": {"split_file": args.split_file, "max_cases": args.max_cases}}
    files, info = dataset_files(config)
    if args.split not in files:
        raise SystemExit(f"{args.dataset} : pas de split {args.split} ({sorted(files)})")
    cases = files[args.split]
    pred_dir = Path(args.pred_dir)
    missing = [c["case_id"] for c in cases if not (pred_dir / f"{c['case_id']}.nii.gz").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} prédictions absentes de {pred_dir} (ex. {missing[0]})")
    rows, lesions = [], []
    for c in cases:
        gt, spacing = load_ras(c["label"])
        pred, _ = load_ras(pred_dir / f"{c['case_id']}.nii.gz")
        row, les = ev.evaluate_case(pred, remap(gt, info.get("label_map")), info["regions"], spacing, c["case_id"])
        rows.append(row)
        lesions += les
    doc = ev.write_report(args.out, rows, lesions, list(info["regions"]), n_boot=args.n_boot, seed=args.seed,
                          dataset=args.dataset, split=args.split, predictions=str(pred_dir))
    head = [r for r in doc["summary"] if r["metrique"] == "dice" and r["sous_groupe"] == "tous"]
    print(json.dumps(head, ensure_ascii=False, indent=1))
    return 0


def compare(args) -> int:
    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    columns = args.columns or [c for c in a.columns if c.endswith(("_dice", "_hd95")) or c == "dice_moyen"]
    out = pd.DataFrame([ev.paired_bootstrap(a, b, col, args.n_boot, args.seed) for col in columns])
    if args.out:
        out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="évaluer un dossier de prédictions")
    r.add_argument("--dataset", required=True)
    r.add_argument("--split", default="test")
    r.add_argument("--pred-dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--split-file")
    r.add_argument("--max-cases", type=int)
    c = sub.add_parser("compare", help="écart apparié entre deux per_case.csv")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--columns", nargs="*")
    c.add_argument("--out")
    for p in (r, c):
        p.add_argument("--n-boot", type=int, default=ev.N_BOOT)
        p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    return run(args) if args.command == "run" else compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
