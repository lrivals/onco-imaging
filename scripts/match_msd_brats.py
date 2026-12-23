"""Correspondance MSD Brain ↔ BraTS 2021 (T19g), écrite dans data/splits/correspondance/.

    python scripts/match_msd_brats.py [--workers 4]

Lit les images FLAIR et les segmentations des deux jeux (data/raw/), réorientées en RAS, et compare tous les
couples (onco.data.correspondance). Les comptes de voxels par label viennent de data/stats/<jeu>_cases.csv.
Les signatures sont gardées en cache dans data/stats/signatures_msd_brats.npz (hors git).

Écrit, dans data/splits/correspondance/ :
- msd_brain_brats2021.csv : une ligne par cas MSD (meilleur cas BraTS, corrélation, second candidat, Dice des
  masques, lien, sujet) ;
- sujets.csv : les sujets qui contiennent au moins un cas MSD (cas MSD, patients BraTS, splits MSD) ;
- msd_brain_brats2021.json : comptes et seuils (rien qui identifie un centre ou un identifiant local).
La table BraTS 2023 GLI (data/raw/brats2021/*Mapping*.xlsx) ne sert qu'à des comptes : cas appariés qui ont un
identifiant BraTS 2017, cas appariés au centre 18.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from onco.data import brats
from onco.data import correspondance as corr
from onco.data.splits import load_split
from onco.paths import SPLITS_DIR, data_dir, load_config

OUT_DIR = SPLITS_DIR / "correspondance"
LINKS = OUT_DIR / "msd_brain_brats2021.csv"
SUBJECTS = OUT_DIR / "sujets.csv"
EXTERNAL_SITE = 18


def _image(arg):
    path, channel = arg
    return corr.image_signature(Path(path), channel)


def _signatures(jobs: dict[str, tuple], func, cache: Path, workers: int) -> dict[str, np.ndarray]:
    known: dict[str, np.ndarray] = {}
    if cache.is_file():
        with np.load(cache) as z:
            known = {k: z[k] for k in z.files}
    todo = {k: v for k, v in jobs.items() if k not in known}
    if todo:
        print(f"{cache.name} : {len(todo)} signatures à calculer", flush=True)
        with ProcessPoolExecutor(workers) as ex:
            for k, sig in zip(todo, ex.map(func, todo.values(), chunksize=8)):
                known[k] = sig
        np.savez(cache, **known)
    return {k: known[k] for k in jobs}


def mapping_table() -> pd.DataFrame | None:
    tables = sorted((data_dir() / "raw" / "brats2021").glob("*Mapping*.xlsx"))
    if not tables:
        return None
    t = pd.read_excel(tables[0])
    t = t[t["BraTS2023"].notna()]
    site = next(c for c in t.columns if c.startswith("Site No"))
    return pd.DataFrame({"case_id": t["BraTS2023"].astype(str), "site": t[site].astype(int),
                         "brats2017": t["BraTS2017"].notna()})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    conf = load_config("data")["datasets"]
    msd_root = data_dir() / conf["msd_brain"]["root"]
    msd_split = load_split(SPLITS_DIR / "msd_brain.csv").set_index("case_id")["split"].to_dict()
    msd_ids = sorted(msd_split)
    missing = [c for c in msd_ids if not (msd_root / "labelsTr" / f"{c}.nii.gz").is_file()]
    if missing:
        print(f"cas MSD absents de {msd_root} : {missing[:5]}", file=sys.stderr)
        return 1
    cases = brats.find_cases(data_dir() / conf["brats2021"]["root"])
    brats_ids = cases["case_id"].tolist()
    patient = dict(zip(cases["case_id"], cases["patient_id"]))
    flair = brats.CHANNELS.index("flair")

    cache = data_dir() / "stats"
    img = _signatures({**{f"msd:{c}": (str(msd_root / "imagesTr" / f"{c}.nii.gz"), flair) for c in msd_ids},
                       **{f"brats:{c}": (p[flair], None) for c, p in zip(brats_ids, cases["image"])}},
                      _image, cache / "signatures_image_msd_brats.npz", args.workers)
    msk = _signatures({**{f"msd:{c}": str(msd_root / "labelsTr" / f"{c}.nii.gz") for c in msd_ids},
                       **{f"brats:{c}": p for c, p in zip(brats_ids, cases["label"])}},
                      corr.mask_signature, cache / "signatures_masque_msd_brats.npz", args.workers)
    ia = np.stack([img[f"msd:{c}"] for c in msd_ids])
    ib = np.stack([img[f"brats:{c}"] for c in brats_ids])
    r_mb, r_mm, r_bb = corr.correlation_matrix(ia, ib), corr.correlation_matrix(ia, ia), corr.correlation_matrix(ib, ib)
    np.fill_diagonal(r_mm, 0.0)
    dice = corr.dice_matrix(np.stack([msk[f"msd:{c}"] for c in msd_ids]),
                            np.stack([msk[f"brats:{c}"] for c in brats_ids]))

    # Calibrage : corrélation entre patients BraTS différents, et entre examens d'un même patient (-000 / -001).
    pats = np.array([patient[c] for c in brats_ids])
    same = pats[:, None] == pats[None, :]
    iu = np.triu_indices(len(brats_ids), 1)
    diff_pat = r_bb[iu][~same[iu]]
    same_pat = r_bb[iu][same[iu]]
    if (diff_pat >= corr.R_PATIENT).any():
        print("des patients BraTS différents dépassent R_PATIENT : seuil à revoir", file=sys.stderr)
        return 1

    stats = {n: pd.read_csv(data_dir() / "stats" / f"{n}_cases.csv").set_index("case_id")
             for n in ("msd_brain", "brats2021")}
    links, subject = corr.link_table(r_mb, r_mm, dice, msd_ids, brats_ids, patient, msd_split,
                                     stats["msd_brain"], stats["brats2021"])
    subj = corr.subject_table(subject, msd_split)
    subj = subj[subj["n_msd"] > 0].reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    links.to_csv(LINKS, index=False)
    subj.to_csv(SUBJECTS, index=False)

    kept = links[links["lien"].isin(corr.RETENUS)]
    both = subj[subj["n_brats"] > 0]
    multi_split = subj[subj["msd_splits"].str.split().map(len) > 1]
    summary = {
        "methode": f"corrélation des FLAIR réorientées en RAS (un voxel sur {corr.STEP_IMAGE} par axe) ; Dice des "
                   f"tumeurs entières (un voxel sur {corr.STEP_MASK}) ; identique = même examen et mêmes comptes "
                   "par label",
        "seuils": {"r_examen": corr.R_EXAMEN, "r_patient": corr.R_PATIENT, "r_ambigu": corr.R_AMBIGU},
        "calibrage": {"r_max_patients_differents": round(float(diff_pat.max()), 4),
                      "couples_patients_differents": int(diff_pat.size),
                      "r_meme_patient_000_001": {"min": round(float(same_pat.min()), 4),
                                                 "max": round(float(same_pat.max()), 4), "n": int(same_pat.size)}},
        "cas_msd": len(links), "cas_brats": len(brats_ids), "patients_brats": int(len(set(pats))),
        "liens": {s: int((links["lien"] == s).sum()) for s in corr.LIENS},
        "cas_msd_lies": int(len(kept)),
        "cas_brats_meme_examen": int(links.loc[links["lien"].isin(["identique", "meme_examen"]),
                                               "brats_case"].nunique()),
        "sujets_avec_msd": int(len(subj)),
        "sujets_msd_et_brats": int(len(both)),
        "sujets_msd_seul": int((subj["n_brats"] == 0).sum()),
        "sujets_plusieurs_cas_msd": int((subj["n_msd"] > 1).sum()),
        "cas_msd_dans_sujets_a_plusieurs_cas": int(subj.loc[subj["n_msd"] > 1, "n_msd"].sum()),
        "sujets_plusieurs_patients_brats": int((subj["n_brats"] > 1).sum()),
        "sujets_msd_dans_plusieurs_splits": int(len(multi_split)),
        "sujets_msd_dans_plusieurs_splits_liste": multi_split["sujet"].tolist(),
    }
    t = mapping_table()
    if t is not None:
        t = t.set_index("case_id")
        hit = set(links.loc[links["lien"].isin(["identique", "meme_examen"]), "brats_case"])
        linked_pat = {p for s in both["brats_patients"] for p in s.split()}
        site_of_patient = t["site"].groupby(t.index.map(brats.patient_id)).agg(set)
        summary["table_brats2023"] = {
            "cas_avec_id_2017": int(t["brats2017"].sum()),
            "cas_avec_id_2017_retrouves_dans_msd": int(t.loc[t.index.isin(hit), "brats2017"].sum()),
            "cas_meme_examen_sans_id_2017": int((~t.loc[t.index.isin(hit), "brats2017"]).sum()),
            f"patients_lies_au_centre_{EXTERNAL_SITE}": int(sum(EXTERNAL_SITE in site_of_patient.get(p, set())
                                                                for p in linked_pat)),
        }
    (OUT_DIR / "msd_brain_brats2021.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_liste")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
