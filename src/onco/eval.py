"""Évaluation des segmentations (lot L3, règles de docs/protocoles-experimentaux.md, section 4).

Par cas et par région (BraTS : WT, TC, ET) :

- **Dice** (`monai.metrics.compute_dice`) avec la règle des cas vides fixée d'avance : vérité et prédiction vides,
  Dice = 1 ; une seule vide, Dice = 0. La colonne `<R>_vide` (`les_deux`, `verite`, `prediction`) permet de
  rapporter ces cas à part ;
- **HD95** en mm (`monai.metrics.compute_hausdorff_distance`, 95e centile, espacement du volume). Cas vides,
  convention BraTS : 0 si les deux sont vides, `HD95_ONE_EMPTY` (373,13 mm, diagonale d'un volume BraTS) si une
  seule l'est ;
- **lésions** : composantes connexes 3D (connexité 26, `onco.data.stats.STRUCT26`) de la vérité d'au moins
  `MIN_LESION_VOXELS` voxels. Une lésion est détectée si la prédiction couvre au moins `DETECTION_COVERAGE` de son
  volume. Une composante prédite (de toute taille) qui ne touche aucun voxel de la vérité est un faux positif.
  Sensibilité par classe de volume (< 1 mL, 1-10 mL, > 10 mL).

Résumé : moyenne et intervalle à 95 % par bootstrap sur les cas (2 000 tirages). La sensibilité par lésion est un
rapport de sommes, rééchantillonné par cas (les lésions d'un même cas restent ensemble). `paired_bootstrap` compare
deux modèles sur les mêmes cas.

Calibration (P2) : `Calibration` accumule, cas par cas, des histogrammes de confiance (15 classes) et la somme du
score de Brier sur la boîte englobante de vérité ∪ prédiction élargie de 10 voxels. Rien n'oblige à stocker les
probabilités : quelques centaines d'octets par cas suffisent pour l'ECE et son bootstrap.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from onco.data.stats import STRUCT26

MIN_LESION_VOXELS = 10
DETECTION_COVERAGE = 0.10
VOLUME_CLASSES = (("lt1ml", 0.0, 1.0), ("1a10ml", 1.0, 10.0), ("gt10ml", 10.0, np.inf))  # mL, [bas, haut[
HD95_BOTH_EMPTY = 0.0
HD95_ONE_EMPTY = 373.13
N_BOOT = 2000
CALIBRATION_BINS = 15
CALIBRATION_MARGIN = 10


# ---------------------------------------------------------------- par cas

def region_masks(label: np.ndarray, regions: Mapping[str, Sequence[int]]) -> dict[str, np.ndarray]:
    """{région: masque booléen} d'une carte de labels (valeurs de `regions`)."""
    return {name: np.isin(label, [int(v) for v in values]) for name, values in regions.items()}


def dice_hd95(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float]) -> tuple[float, float, str]:
    """Dice, HD95 (mm) et état vide ('', 'les_deux', 'verite', 'prediction') de deux masques booléens 3D."""
    import torch
    from monai.metrics import compute_dice, compute_hausdorff_distance

    p_any, g_any = bool(pred.any()), bool(gt.any())
    if not p_any and not g_any:
        return 1.0, HD95_BOTH_EMPTY, "les_deux"
    if not p_any or not g_any:
        return 0.0, HD95_ONE_EMPTY, "verite" if not g_any else "prediction"
    p = torch.from_numpy(np.ascontiguousarray(pred))[None, None].float()
    g = torch.from_numpy(np.ascontiguousarray(gt))[None, None].float()
    dice = float(compute_dice(p, g, include_background=True, ignore_empty=False)[0, 0])
    hd = float(compute_hausdorff_distance(p, g, include_background=True, percentile=95,
                                          spacing=[float(s) for s in spacing])[0, 0])
    return dice, hd, ""


def volume_class(ml: float) -> str:
    return next(name for name, lo, hi in VOLUME_CLASSES if lo <= ml < hi)


def lesion_detection(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float],
                     min_voxels: int = MIN_LESION_VOXELS,
                     coverage: float = DETECTION_COVERAGE) -> tuple[list[dict], int]:
    """Lésions de la vérité (une ligne chacune : volume, couverture, détectée) et nombre de faux positifs."""
    voxel_ml = float(np.prod(spacing)) / 1000.0
    rows = []
    comps, k = ndimage.label(gt, structure=STRUCT26)
    if k:
        sizes = np.bincount(comps.ravel(), minlength=k + 1)
        covered = np.bincount(comps[pred].ravel(), minlength=k + 1)
        for i in range(1, k + 1):
            if sizes[i] < min_voxels:
                continue
            ml = float(sizes[i]) * voxel_ml
            cov = float(covered[i]) / float(sizes[i])
            rows.append({"voxels": int(sizes[i]), "volume_ml": ml, "classe": volume_class(ml),
                         "couverture": cov, "detectee": bool(cov >= coverage)})
    pcomps, kp = ndimage.label(pred, structure=STRUCT26)
    touching = np.unique(pcomps[gt & pred]) if kp else np.array([], int)
    n_fp = int(kp - np.count_nonzero(touching))
    return rows, n_fp


def evaluate_case(pred_label: np.ndarray, gt_label: np.ndarray, regions: Mapping[str, Sequence[int]],
                  spacing: Sequence[float], case_id: str = "") -> tuple[dict, list[dict]]:
    """Ligne du CSV par cas et lignes des lésions, pour deux cartes de labels de même forme (même repère)."""
    if pred_label.shape != gt_label.shape:
        raise ValueError(f"{case_id} : prédiction {pred_label.shape} et vérité {gt_label.shape} de formes différentes")
    voxel_ml = float(np.prod(spacing)) / 1000.0
    row, lesion_rows = {"case_id": case_id}, []
    preds, gts = region_masks(pred_label, regions), region_masks(gt_label, regions)
    for name in regions:
        p, g = preds[name], gts[name]
        dice, hd, empty = dice_hd95(p, g, spacing)
        lesions, n_fp = lesion_detection(p, g, spacing)
        row.update({f"{name}_dice": dice, f"{name}_hd95": hd, f"{name}_vide": empty,
                    f"{name}_gt_ml": float(g.sum()) * voxel_ml, f"{name}_pred_ml": float(p.sum()) * voxel_ml,
                    f"{name}_lesions": len(lesions), f"{name}_detectees": sum(r["detectee"] for r in lesions),
                    f"{name}_fp": n_fp})
        for cls, _, _ in VOLUME_CLASSES:
            in_cls = [r for r in lesions if r["classe"] == cls]
            row[f"{name}_lesions_{cls}"] = len(in_cls)
            row[f"{name}_detectees_{cls}"] = sum(r["detectee"] for r in in_cls)
        lesion_rows += [{"case_id": case_id, "region": name, **r} for r in lesions]
    row["dice_moyen"] = float(np.mean([row[f"{n}_dice"] for n in regions]))
    return row, lesion_rows


# ---------------------------------------------------------------- calibration

def calibration_region(gt_fg: np.ndarray, pred_fg: np.ndarray, margin: int = CALIBRATION_MARGIN) -> np.ndarray:
    """Boîte englobante de vérité ∪ prédiction, élargie de `margin` voxels (bornée au volume). Vide si les deux le sont."""
    union = gt_fg | pred_fg
    mask = np.zeros(union.shape, bool)
    if not union.any():
        return mask
    idx = np.nonzero(union)
    sl = tuple(slice(max(0, int(i.min()) - margin), min(n, int(i.max()) + margin + 1))
               for i, n in zip(idx, union.shape))
    mask[sl] = True
    return mask


class Calibration:
    """Histogrammes de confiance (classe prédite) accumulés cas par cas, sans garder les probabilités.

    Par cas, un tableau (3, n_bins + 1) : sur les n_bins premières colonnes, effectif, somme des confiances et nombre
    de voxels justes par classe de confiance ; dernière colonne : somme du Brier multiclasse et nombre de voxels.
    L'ECE et le Brier se calculent sur la somme de n'importe quels cas (bootstrap)."""

    def __init__(self, n_bins: int = CALIBRATION_BINS):
        self.n_bins = n_bins
        self.cases: dict[str, np.ndarray] = {}

    def add(self, case_id: str, probs: np.ndarray, label: np.ndarray, mask: np.ndarray | None = None) -> dict:
        """`probs` (C, ...) somme à 1 sur C ; `label` (...) entier ; `mask` (...) voxels comptés (tous si None)."""
        if mask is not None:
            probs, label = probs[:, mask], label[mask]
        else:
            probs, label = probs.reshape(probs.shape[0], -1), label.ravel()
        probs = probs.astype(np.float64)
        label = label.astype(np.int64)
        conf = probs.max(axis=0)
        correct = probs.argmax(axis=0) == label
        bins = np.minimum((conf * self.n_bins).astype(np.int64), self.n_bins - 1)
        h = np.zeros((3, self.n_bins + 1))
        h[0, :-1] = np.bincount(bins, minlength=self.n_bins)
        h[1, :-1] = np.bincount(bins, weights=conf, minlength=self.n_bins)
        h[2, :-1] = np.bincount(bins, weights=correct, minlength=self.n_bins)
        brier = (probs ** 2).sum(axis=0) - 2 * np.take_along_axis(probs, label[None], axis=0)[0] + 1
        h[0, -1], h[1, -1] = float(brier.sum()), float(label.size)
        self.cases[case_id] = h
        return self.metrics(h)

    @staticmethod
    def metrics(h: np.ndarray) -> dict:
        """ECE (Σ |justes − Σ confiances| / N, par classe de confiance) et Brier moyen par voxel."""
        n = h[0, :-1].sum()
        if n == 0:
            return {"ece": float("nan"), "brier": float("nan"), "voxels": 0}
        return {"ece": float(np.abs(h[2, :-1] - h[1, :-1]).sum() / n), "brier": float(h[0, -1] / h[1, -1]),
                "voxels": int(n)}

    def total(self, case_ids: Sequence[str] | None = None) -> np.ndarray:
        ids = list(self.cases) if case_ids is None else list(case_ids)
        return sum((self.cases[c] for c in ids), np.zeros((3, self.n_bins + 1)))

    def bootstrap(self, n_boot: int = N_BOOT, seed: int = 0) -> dict:
        """ECE et Brier de l'ensemble des cas, avec intervalles à 95 % (rééchantillonnage des cas)."""
        ids = [c for c in self.cases if self.cases[c][0, :-1].sum() > 0]
        if not ids:
            return {}
        stack = np.stack([self.cases[c] for c in ids])
        draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
        boot = [self.metrics(stack[d].sum(axis=0)) for d in draws]
        full = self.metrics(stack.sum(axis=0))
        return {key: (full[key], *_ci(np.array([b[key] for b in boot]))) for key in ("ece", "brier")}

    def save(self, path: Path) -> None:
        ids = list(self.cases)
        hist = np.stack([self.cases[c] for c in ids]) if ids else np.zeros((0, 3, self.n_bins + 1))
        np.savez_compressed(path, case_id=np.array(ids, dtype=str), hist=hist)

    @classmethod
    def load(cls, path: Path) -> Calibration:
        z = np.load(path)
        cal = cls(z["hist"].shape[-1] - 1)
        cal.cases = {str(c): h for c, h in zip(z["case_id"], z["hist"])}
        return cal


# ---------------------------------------------------------------- résumé et bootstrap

def _ci(boot: np.ndarray) -> tuple[float, float]:
    boot = boot[~np.isnan(boot)]
    if not boot.size:
        return float("nan"), float("nan")
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_mean(values: Sequence[float], n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Moyenne et intervalle à 95 % (percentiles du bootstrap sur les cas)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if not v.size:
        return float("nan"), float("nan"), float("nan")
    draws = np.random.default_rng(seed).integers(0, v.size, (n_boot, v.size))
    return (float(v.mean()), *_ci(v[draws].mean(axis=1)))


def bootstrap_ratio(num: Sequence[float], den: Sequence[float], n_boot: int = N_BOOT,
                    seed: int = 0) -> tuple[float, float, float]:
    """Σ num / Σ den (sensibilité par lésion), cas rééchantillonnés ensemble : intervalle à 95 %."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    draws = np.random.default_rng(seed).integers(0, num.size, (n_boot, num.size))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = num[draws].sum(axis=1) / den[draws].sum(axis=1)
    return (float(num.sum() / den.sum()), *_ci(boot))


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, column: str, n_boot: int = N_BOOT,
                     seed: int = 0) -> dict:
    """Écart moyen b − a sur les cas communs (appariés par case_id), intervalle à 95 %.
    « Démontré » : l'intervalle exclut 0."""
    m = a[["case_id", column]].merge(b[["case_id", column]], on="case_id", suffixes=("_a", "_b"))
    diff = (m[f"{column}_b"] - m[f"{column}_a"]).to_numpy(float)
    est, lo, hi = bootstrap_mean(diff, n_boot, seed)
    return {"metrique": column, "n": int(len(m)), "ecart": est, "ic_bas": lo, "ic_haut": hi,
            "demontre": bool(lo > 0 or hi < 0)}


def summarize(per_case: pd.DataFrame, regions: Sequence[str], n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Une ligne par (métrique, région, sous-groupe) : valeur, intervalle à 95 %, effectif."""
    rows = []

    def add(metric, region, subgroup, n, est):
        rows.append({"metrique": metric, "region": region, "sous_groupe": subgroup, "n": int(n),
                     "valeur": est[0], "ic_bas": est[1], "ic_haut": est[2]})

    n = len(per_case)
    add("dice", "moyenne", "tous", n, bootstrap_mean(per_case["dice_moyen"], n_boot, seed))
    for r in regions:
        add("dice", r, "tous", n, bootstrap_mean(per_case[f"{r}_dice"], n_boot, seed))
        add("hd95_mm", r, "tous", n, bootstrap_mean(per_case[f"{r}_hd95"], n_boot, seed))
        empty_gt = per_case[f"{r}_vide"].isin(["les_deux", "verite"])
        add("dice", r, "verite_non_vide", int((~empty_gt).sum()),
            bootstrap_mean(per_case.loc[~empty_gt, f"{r}_dice"], n_boot, seed))
        add("dice", r, "verite_vide", int(empty_gt.sum()),
            bootstrap_mean(per_case.loc[empty_gt, f"{r}_dice"], n_boot, seed))
        add("sensibilite_lesion", r, "toutes", int(per_case[f"{r}_lesions"].sum()),
            bootstrap_ratio(per_case[f"{r}_detectees"], per_case[f"{r}_lesions"], n_boot, seed))
        for cls, _, _ in VOLUME_CLASSES:
            add("sensibilite_lesion", r, cls, int(per_case[f"{r}_lesions_{cls}"].sum()),
                bootstrap_ratio(per_case[f"{r}_detectees_{cls}"], per_case[f"{r}_lesions_{cls}"], n_boot, seed))
        add("faux_positifs_par_cas", r, "tous", n, bootstrap_mean(per_case[f"{r}_fp"], n_boot, seed))
    return pd.DataFrame(rows)


def write_report(out_dir: Path, case_rows: list[dict], lesion_rows: list[dict], regions: Sequence[str],
                 calibration: Calibration | None = None, n_boot: int = N_BOOT, seed: int = 0, **meta) -> dict:
    """Écrit per_case.csv, lesions.csv, summary.csv, summary.json (et calibration.npz) dans `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_case = pd.DataFrame(case_rows)
    per_case.to_csv(out / "per_case.csv", index=False)
    pd.DataFrame(lesion_rows, columns=["case_id", "region", "voxels", "volume_ml", "classe", "couverture",
                                       "detectee"]).to_csv(out / "lesions.csv", index=False)
    summary = summarize(per_case, regions, n_boot, seed) if len(per_case) else pd.DataFrame()
    if calibration is not None and calibration.cases:
        calibration.save(out / "calibration.npz")
        extra = [{"metrique": key, "region": "boite_englobante", "sous_groupe": "tous", "n": len(calibration.cases),
                  "valeur": est[0], "ic_bas": est[1], "ic_haut": est[2]}
                 for key, est in calibration.bootstrap(n_boot, seed).items()]
        summary = pd.concat([summary, pd.DataFrame(extra)], ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)
    doc = {**meta, "cases": int(len(per_case)), "n_boot": n_boot, "seed": seed,
           "regles": {"min_lesion_voxels": MIN_LESION_VOXELS, "detection_coverage": DETECTION_COVERAGE,
                      "hd95_both_empty_mm": HD95_BOTH_EMPTY, "hd95_one_empty_mm": HD95_ONE_EMPTY,
                      "calibration_bins": CALIBRATION_BINS, "calibration_margin_voxels": CALIBRATION_MARGIN},
           "summary": json.loads(summary.to_json(orient="records"))}
    (out / "summary.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return doc
