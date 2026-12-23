"""FROC LIDC par seuil d'accord des lecteurs (lot L9, protocole P5).

    python scripts/evaluate_lidc.py --pred-dir P --out O [--split test] [--readers 1 2 3 4] [--compare 1 3]
                                    [--processed-dir D] [--split-file F] [--ignored-as-fp]

Lit les cartes de probabilité `<pred-dir>/<case_id>.nii.gz` (même grille RAS que images/), la vérité de
scripts/convert_lidc.py sans la refaire (instances/<case_id>.nii.gz, nodules.csv) et le split (data/splits/lidc.csv).
Les cas de `lidc.excluded_cases` sont écartés ; une prédiction manquante est une erreur. Une carte de labels 0/1 est
acceptée (score 1 pour chaque candidat : la FROC se réduit à un point) et signalée. Règles : onco.froc.

Écrit dans `out` : froc_points.csv, froc_courbe.csv, sensibilite_diametre.csv, dice.csv, nodules.csv,
candidats.csv (une ligne par seuil d'accord et par point, nodule ou candidat, colonne `min_lecteurs`),
ecart_apparie.csv et summary.json (règles comprises).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from onco import eval as ev
from onco import froc
from onco.data import lidc
from onco.data.splits import load_split
from onco.paths import SPLITS_DIR, data_dir, load_config


def load_ras(path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.as_closest_canonical(nib.load(str(path)))
    return np.asanyarray(img.dataobj), img.affine


def read_prediction(path, affine: np.ndarray) -> tuple[np.ndarray, bool]:
    """Carte de probabilité (float32) et vrai si c'est une carte de labels 0/1."""
    data, aff = load_ras(path)
    if not np.allclose(aff, affine, atol=1e-3):
        raise ValueError(f"{path} : grille différente de la vérité")
    data = np.asarray(data, np.float32)
    if data.size and (np.nanmin(data) < 0 or np.nanmax(data) > 1 or np.isnan(data).any()):
        raise ValueError(f"{path} : valeurs hors de [0, 1] (probabilités ou labels 0/1 attendus)")
    return data, bool(np.isin(data, (0.0, 1.0)).all())


def _records(df: pd.DataFrame) -> list[dict]:
    """Lignes JSON ; un seuil −inf (tous les candidats gardés) devient null."""
    return json.loads(df.replace([np.inf, -np.inf], np.nan).to_json(orient="records"))


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--processed-dir", default=None, help="défaut : data/<datasets.lidc.root de configs/data.yaml>")
    ap.add_argument("--readers", type=int, nargs="+", default=list(lidc.AGREEMENT_LEVELS))
    ap.add_argument("--compare", type=int, nargs=2, default=[1, 3], metavar=("A", "B"))
    ap.add_argument("--ignored-as-fp", action="store_true",
                    help="un candidat qui ne touche que des nodules sous le seuil d'accord est un faux positif")
    ap.add_argument("--candidate-threshold", type=float, default=froc.CANDIDATE_THRESHOLD)
    ap.add_argument("--n-boot", type=int, default=ev.N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    processed = Path(args.processed_dir or data_dir() / load_config("data")["datasets"]["lidc"]["root"])
    split_file = Path(args.split_file or SPLITS_DIR / "lidc.csv")
    split = load_split(split_file)
    cases = split.loc[split["split"] == args.split, "case_id"].tolist()
    if not cases:
        raise SystemExit(f"{split_file} : aucun cas dans le split {args.split}")
    excluded = lidc.excluded_cases(processed)
    kept = [c for c in cases if c not in excluded]
    pred_dir = Path(args.pred_dir)
    missing = [c for c in kept if not (pred_dir / f"{c}.nii.gz").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} prédictions absentes de {pred_dir} (ex. {missing[0]})")
    absent = [c for c in kept if not (processed / "instances" / f"{c}.nii.gz").is_file()]
    if absent:
        raise SystemExit(f"{len(absent)} vérités absentes de {processed / 'instances'} (ex. {absent[0]})")
    levels = sorted(set(args.readers) | set(args.compare))
    nodules = lidc.read_nodules(processed)

    scans, label_maps = [], []
    for i, c in enumerate(kept, 1):
        inst, affine = load_ras(processed / "instances" / f"{c}.nii.gz")
        prob, is_label = read_prediction(pred_dir / f"{c}.nii.gz", affine)
        if is_label:
            label_maps.append(c)
        nod = lidc.case_nodules(nodules, c)
        scans.append(froc.scan_candidates(prob, np.asarray(inst, np.int64), nod["nodule"], nod["n_readers"],
                                          nod["diameter_mm"], c, args.candidate_threshold))
        del prob, inst
        print(f"[{i}/{len(kept)}] {c} : {len(scans[-1].scores)} candidats, {len(nod)} nodules", flush=True)
    if label_maps:
        print(f"attention : {len(label_maps)} carte(s) de labels 0/1 (score 1 par candidat), ex. {label_maps[0]}",
              flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {name: [] for name in ("froc_points", "froc_courbe", "sensibilite_diametre", "dice", "nodules",
                                    "candidats")}
    by_level, summary = {}, {}
    for k in levels:
        sf = [froc.scan_froc(s, k, args.ignored_as_fp) for s in scans]
        by_level[k] = sf
        rep = froc.froc_report(sf, n_boot=args.n_boot, seed=args.seed)
        thr = rep["seuil_fonctionnement"]
        tag = {"min_lecteurs": k}
        tables["froc_points"].append(rep["points"].assign(**tag))
        tables["froc_courbe"].append(froc.froc_curve(sf).assign(**tag))
        tables["sensibilite_diametre"].append(rep["diametres"].assign(**tag))
        tables["dice"].append(pd.DataFrame([{**tag, **rep["dice"]}]))
        tables["nodules"].append(pd.DataFrame([{**tag, **r} for s in sf for r in froc.nodule_rows(s, thr)]))
        tables["candidats"].append(pd.DataFrame([{**tag, **r} for s in sf for r in froc.candidate_rows(s, thr)]))
        summary[str(k)] = {"scans": rep["scans"], "nodules_reference": rep["nodules"],
                           "faux_positifs": rep["faux_positifs"], "seuil_fonctionnement": _finite(thr),
                           "points": _records(rep["points"]), "diametres": _records(rep["diametres"]),
                           "dice": rep["dice"]}
    for name, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(out / f"{name}.csv", index=False)
    a, b = args.compare
    diff = {"verite_a": f"min_lecteurs={a}", "verite_b": f"min_lecteurs={b}",
            **froc.paired_difference(by_level[a], by_level[b], froc.OPERATING_FP, args.n_boot, args.seed)}
    pd.DataFrame([diff]).to_csv(out / "ecart_apparie.csv", index=False)
    doc = {"split": args.split, "split_file": split_file.name, "predictions": pred_dir.name,
           "cas_du_split": len(cases), "cas_evalues": len(kept),
           "cas_ecartes": {c: excluded[c] for c in cases if c in excluded},
           "entree": "labels_0_1" if len(label_maps) == len(kept) else
           ("mixte" if label_maps else "probabilites"), "cartes_de_labels": label_maps,
           "n_boot": args.n_boot, "seed": args.seed,
           "regles": {"candidats": "composantes connexes 26 de la probabilité >= seuil candidat",
                      "seuil_candidat": args.candidate_threshold, "score": "probabilité maximale du candidat",
                      "min_lesion_voxels": ev.MIN_LESION_VOXELS, "detection_coverage": ev.DETECTION_COVERAGE,
                      "nodules_sous_le_seuil": "faux_positifs" if args.ignored_as_fp else "ignores",
                      "fp_rates": list(froc.FP_RATES), "point_de_fonctionnement_fp": froc.OPERATING_FP,
                      "classes_diametre_mm": [[n, lo, None if np.isinf(hi) else hi]
                                              for n, lo, hi in froc.DIAMETER_CLASSES]},
           "par_seuil": summary, "ecart_apparie": diff}
    (out / "summary.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False, default=float) + "\n")
    print(json.dumps(diff, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
