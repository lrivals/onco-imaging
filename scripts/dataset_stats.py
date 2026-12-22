"""Statistiques d'un jeu (T18) : data/stats/<jeu>_cases.csv (un cas par ligne) et
docs/stats/<jeu>.md (agrégats par split, versionnés).

    python scripts/dataset_stats.py msd_brain msd_liver lidc [--workers 4]

- MSD : lit les NIfTI de data/raw/msd/<tâche> (jeu téléchargé).
- LIDC : les annotations et la géométrie viennent de la base pylidc (sans les DICOM) ; les
  statistiques d'image (HU, volumes des masques) s'ajoutent pour les cas déjà convertis.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from onco.data import lidc, msd, stats
from onco.data.splits import load_split
from onco.paths import ROOT, SPLITS_DIR, data_dir, load_config

DOCS = ROOT / "docs" / "stats"


def _one(args):
    cid, image, label, labels, regions = args
    try:
        return {"case_id": cid, **stats.case_stats(image, label, labels, regions)}
    except Exception as e:  # noqa: BLE001
        return {"case_id": cid, "issues": f"{e.__class__.__name__}: {e}"}


def image_stats(cases: pd.DataFrame, conf: dict, workers: int) -> pd.DataFrame:
    labels = {int(k): v for k, v in conf["labels"].items()}
    jobs = [(r.case_id, r.image, r.label, labels, conf["regions"]) for r in cases.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_one, jobs, chunksize=1))
    return pd.DataFrame(rows)


def geometry_section(df: pd.DataFrame) -> list[str]:
    out = ["## Géométrie (après lecture NIfTI)", "",
           stats.table(df, {"nx": "voxels x", "ny": "voxels y", "nz": "voxels z", "sx": "espacement x (mm)",
                            "sy": "espacement y (mm)", "sz": "espacement z (mm)",
                            "extent_z_mm": "étendue z (mm)"}), "",
           f"Orientation : {stats.counts(df['axcodes'])}.", ""]
    if "issues" in df and df["issues"].fillna("").ne("").any():
        out += [f"Cas avec problème : {int(df['issues'].fillna('').ne('').sum())}.", ""]
    return out


def label_section(df: pd.DataFrame, conf: dict) -> list[str]:
    out = ["## Classes et lésions", ""]
    cols = {f"label{k}_voxels": f"voxels « {v} »" for k, v in conf["labels"].items()}
    cols.update({"foreground_fraction": "fraction de voxels non fond"})
    for name in conf["regions"]:
        cols.update({f"{name}_ml": f"{name} : volume (mL)", f"{name}_fraction": f"{name} : fraction du volume",
                     f"{name}_lesions": f"{name} : lésions (composantes)",
                     f"{name}_largest_ml": f"{name} : plus grande lésion (mL)"})
    out += [stats.table(df, cols, digits=4), ""]
    for name in conf["regions"]:
        col = f"{name}_ml"
        if col in df:
            absent = int((pd.to_numeric(df[col], errors="coerce") == 0).sum())
            out.append(f"- {name} absent dans {absent} cas sur {len(df)}.")
            frac = pd.to_numeric(df[f"{name}_fraction"], errors="coerce")
            frac = frac[frac > 0]
            if len(frac):
                out.append(f"- Déséquilibre {name} : 1 voxel sur {1 / frac.median():.0f} en médiane "
                           f"(1 sur {1 / frac.quantile(0.9):.0f} à 1 sur {1 / frac.quantile(0.1):.0f}, déciles).")
    unexpected = df.get("unexpected_labels", pd.Series(dtype=str)).fillna("")
    if unexpected.ne("").any():
        out.append(f"- Labels inattendus dans {int(unexpected.ne('').sum())} cas.")
    return out + [""]


def intensity_section(df: pd.DataFrame, conf: dict) -> list[str]:
    cols = {}
    names = {"MR": ["FLAIR", "T1w", "T1gd", "T2w"]}.get(conf["modality"], ["CT (HU)"])
    for c, n in enumerate(names):
        cols.update({f"c{c}_p1": f"{n} p1", f"c{c}_p50": f"{n} médiane", f"c{c}_p99": f"{n} p99"})
    note = ("Percentiles sur les voxels non nuls (IRM, fond nul)." if conf["modality"] == "MR"
            else "Percentiles sur tout le volume, unités Hounsfield. Des valeurs sous -1024 sont le "
                 "remplissage hors du champ de vue du scanner : à écrêter au prétraitement.")
    return ["## Intensités", "", note, "", stats.table(df, cols, by=None, digits=1), ""]


def msd_report(name: str, conf: dict, workers: int) -> tuple[pd.DataFrame, list[str]]:
    root = data_dir() / conf["root"]
    if not (root / ".complete").is_file():
        raise FileNotFoundError(f"{name} non téléchargé : tools/get_datasets.sh download {name}")
    cases = msd.training_cases(msd.read_index(root / "dataset.json"), root)
    df = image_stats(cases, conf, workers)
    df = df.merge(load_split(SPLITS_DIR / f"{name}.csv")[["case_id", "split"]], on="case_id", how="left")
    lines = [f"Cas annotés : {len(df)} (cas imagesTs sans label exclus)." , ""]
    lines += geometry_section(df) + intensity_section(df, conf) + label_section(df, conf)
    return df, lines


def lidc_report(conf: dict, workers: int) -> tuple[pd.DataFrame, list[str]]:
    pl = lidc.load_pylidc()
    scans = lidc.scan_table(pl)
    nod_path = data_dir() / conf["root"] / "nodules.csv"
    nodules = pd.read_csv(nod_path) if nod_path.is_file() else lidc.nodule_table(pl)
    split = load_split(SPLITS_DIR / "lidc.csv")[["case_id", "split"]]
    scans = scans.merge(split, on="case_id", how="left")
    per_scan = nodules.groupby("case_id").size().rename("nodules")
    scans = scans.merge(per_scan, on="case_id", how="left").fillna({"nodules": 0})
    nodules = nodules.merge(split, on="case_id", how="left")
    lines = [f"Scans CT : {len(scans)} ; patients : {scans['patient_id'].nunique()} ; "
             f"nodules annotés (≥ 3 mm, groupes d'annotations de lecteurs différents) : {len(nodules)}.", "",
             "## Scans (base d'annotations pylidc)", "",
             stats.table(scans, {"slice_thickness": "épaisseur de coupe (mm)", "pixel_spacing": "pixel (mm)",
                                 "slice_spacing": "écart entre coupes (mm)", "n_slices": "coupes",
                                 "nodules": "nodules par scan"}), "",
             f"Produit de contraste : {stats.counts(scans['contrast_used'].map({True: 'oui', False: 'non'}))}.",
             f"Scans sans nodule annoté : {int((scans['nodules'] == 0).sum())}.", "",
             "## Nodules (médiane des lecteurs)", "",
             stats.table(nodules, {"diameter_mm": "diamètre (mm)", "volume_mm3": "volume (mm³)",
                                   "malignancy": "malignité (1-5)", "subtlety": "subtilité (1-5)",
                                   "n_readers": "lecteurs ayant tracé le nodule"}), "",
             f"Lecteurs par nodule : {stats.counts(nodules['n_readers'])}.",
             f"Malignité médiane ≥ 4 (suspect) : {int((nodules['malignancy'] >= 4).sum())} nodules ; "
             f"≤ 2 : {int((nodules['malignancy'] <= 2).sum())} ; = 3 (indéterminé) : "
             f"{int((nodules['malignancy'] == 3).sum())}.",
             f"Groupes de plus de 4 annotations (LIDC : 4 lecteurs au plus, donc nodules voisins "
             f"fusionnés par le regroupement de pylidc) : {int((nodules['n_readers'] > 4).sum())}.", ""]
    df = scans
    proc = data_dir() / conf["root"]
    excluded = lidc.excluded_cases(proc)
    done = [cid for cid in scans["case_id"]
            if (proc / "labels" / f"{cid}.nii.gz").is_file() and cid not in excluded]
    if excluded:
        reasons = pd.Series([r.split(":")[0] for r in excluded.values()]).value_counts()
        lines += [f"Cas convertis écartés des statistiques d'image ({len(excluded)}, détail dans "
                  f"`conversion.csv`) : " + ", ".join(f"{k} : {v}" for k, v in reasons.items()) + ".", ""]
    if done:
        cases = pd.DataFrame({"case_id": done,
                              "image": [str(proc / "images" / f"{c}.nii.gz") for c in done],
                              "label": [str(proc / "labels" / f"{c}.nii.gz") for c in done]})
        img = image_stats(cases, conf, workers).merge(split, on="case_id", how="left")
        df = scans.merge(img.drop(columns=["split"]), on="case_id", how="left")
        lines += [f"## Images converties ({len(done)} cas sur {len(scans)})", ""]
        sub = geometry_section(img) + intensity_section(img, conf) + label_section(img, conf)
        lines += [("#" + s) if s.startswith("## ") else s for s in sub]
    else:
        lines += ["Images : aucune série convertie pour l'instant (scripts/convert_lidc.py).", ""]
    return df, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    config = load_config("data")["datasets"]
    status = 0
    for name in args.datasets:
        conf = config[name]
        try:
            df, lines = lidc_report(conf, args.workers) if conf["kind"] == "lidc" else msd_report(name, conf, args.workers)
        except FileNotFoundError as e:
            print(f"{name}: {e}", file=sys.stderr)
            status = 1
            continue
        out = data_dir() / "stats"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"{name}_cases.csv", index=False)
        DOCS.mkdir(parents=True, exist_ok=True)
        head = [f"# Statistiques : {name}", "",
                f"Produit par `scripts/dataset_stats.py {name}` le {date.today().isoformat()}. "
                "Valeurs : médiane [Q1 ; Q3] (min ; max). Détail par cas : `data/stats/"
                f"{name}_cases.csv` (hors git).", ""]
        (DOCS / f"{name}.md").write_text("\n".join(head + lines) + "\n", encoding="utf-8")
        print(f"{name}: {len(df)} lignes → docs/stats/{name}.md")
    return status


if __name__ == "__main__":
    sys.exit(main())
