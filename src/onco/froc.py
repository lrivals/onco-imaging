"""FROC par nodule (lot L9, protocole P5 de docs/protocoles-experimentaux.md).

Règles, reprises de onco.eval (L3) :

- **candidats** : composantes connexes 3D (connexité 26) de la carte de probabilité ≥ `CANDIDATE_THRESHOLD`
  (0,5 : détection tirée du masque) ; score d'un candidat = probabilité maximale de la composante ;
- **nodules de référence** : instances de la vérité d'au moins `MIN_LESION_VOXELS` voxels retenues par la vérité
  choisie (LIDC : `n_readers` ≥ seuil d'accord). Les autres sont **ignorés** : un candidat qui ne touche que des
  nodules ignorés n'est ni vrai ni faux positif (règle LUNA16). Option `ignored_as_fp` : les nodules sous le seuil
  d'accord deviennent du fond, et un candidat qui ne touche qu'eux est un faux positif ; un nodule trop petit reste
  neutre, comme dans onco.eval ;
- un nodule de référence est **détecté au seuil de score t** si les candidats de score ≥ t couvrent au moins
  `DETECTION_COVERAGE` de son volume. Un candidat qui ne touche aucun nodule est un faux positif.

Calcul : par scan, un score de détection par nodule (cumul des recouvrements par score décroissant ; −inf si la
couverture n'est jamais atteinte) et un score par faux positif (`scan_froc`, petits tableaux seulement). La
sensibilité à r FP/scan est la meilleure atteinte avec au plus r FP/scan, sans extrapolation. Intervalles à 95 % par
bootstrap sur les scans (`N_BOOT` tirages, mêmes tirages que onco.eval pour une même graine) : le point de
fonctionnement est recalculé à chaque tirage. `paired_difference` compare deux vérités sur les mêmes scans.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from onco.data.stats import STRUCT26
from onco.eval import DETECTION_COVERAGE, MIN_LESION_VOXELS, N_BOOT, _ci

CANDIDATE_THRESHOLD = 0.5
FP_RATES = (0.5, 1.0, 2.0, 4.0, 8.0)
OPERATING_FP = 2.0
DIAMETER_CLASSES = (("lt6mm", 0.0, 6.0), ("6a10mm", 6.0, 10.0), ("10a20mm", 10.0, 20.0),
                    ("gt20mm", 20.0, np.inf))  # mm, [bas, haut[
REFERENCE, IGNORED_READERS, IGNORED_SIZE = "reference", "ignore_lecteurs", "ignore_taille"


def diameter_class(mm: float) -> str:
    return next((name for name, lo, hi in DIAMETER_CLASSES if lo <= mm < hi), "inconnu")


# ---------------------------------------------------------------- fonctions pures

def candidates(prob: np.ndarray, threshold: float = CANDIDATE_THRESHOLD) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carte des candidats (0 fond, 1..n), score (probabilité max) et volume (voxels) de chacun."""
    lab, n = ndimage.label(prob >= threshold, structure=STRUCT26)
    if not n:
        return lab, np.zeros(0), np.zeros(0, np.int64)
    scores = np.asarray(ndimage.maximum(prob, lab, np.arange(1, n + 1)), float)
    return lab, scores, np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(np.int64)


def contacts(cand_labels: np.ndarray, instances: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paires (candidat 0..n-1, valeur d'instance ≥ 1, voxels communs) des candidats qui touchent une instance."""
    both = (cand_labels > 0) & (instances > 0)
    c, v = cand_labels[both].astype(np.int64), instances[both].astype(np.int64)
    if not c.size:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    base = int(v.max()) + 1
    keys, counts = np.unique(c * base + v, return_counts=True)
    return keys // base - 1, keys % base, counts.astype(np.int64)


def detection_score(scores: np.ndarray, overlaps: np.ndarray, volume: int,
                    coverage: float = DETECTION_COVERAGE) -> float:
    """Plus grand seuil t tel que les candidats de score ≥ t couvrent `coverage` du volume ; −inf sinon."""
    if volume <= 0 or not len(scores):
        return -np.inf
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    cum = np.cumsum(np.asarray(overlaps, float)[order]) / float(volume)
    hit = np.flatnonzero(cum >= coverage)
    return float(np.asarray(scores, float)[order][hit[0]]) if hit.size else -np.inf


# ---------------------------------------------------------------- par scan

@dataclass
class ScanCandidates:
    """Ce qu'il faut garder d'un scan, indépendamment de la vérité choisie (aucun volume)."""

    case_id: str
    scores: np.ndarray          # (candidats,)
    voxels: np.ndarray          # (candidats,)
    nodule_id: np.ndarray       # (nodules,) ; valeur d'instance = nodule_id + 1
    nodule_voxels: np.ndarray
    n_readers: np.ndarray
    diameter_mm: np.ndarray
    contact_cand: np.ndarray    # (contacts,) indice de candidat
    contact_nod: np.ndarray     # (contacts,) indice de nodule (ligne de nodule_id)
    contact_overlap: np.ndarray


def scan_candidates(prob: np.ndarray, instances: np.ndarray, nodule_id: Sequence[int], n_readers: Sequence[int],
                    diameter_mm: Sequence[float], case_id: str = "",
                    threshold: float = CANDIDATE_THRESHOLD) -> ScanCandidates:
    """Candidats et recouvrements d'un scan. `instances` : 0 fond, n + 1 pour le nodule `n` de `nodule_id`.
    Une valeur d'instance sans nodule correspondant est une erreur (numérotation incohérente)."""
    if prob.shape != instances.shape:
        raise ValueError(f"{case_id} : prédiction {prob.shape} et vérité {instances.shape} de formes différentes")
    nodule_id = np.asarray(nodule_id, np.int64)
    lab, scores, voxels = candidates(np.asarray(prob, np.float32), threshold)
    values = np.bincount(instances.ravel().astype(np.int64), minlength=int(nodule_id.max(initial=-1)) + 2)
    unknown = sorted(set(np.flatnonzero(values[1:]) + 1) - set((nodule_id + 1).tolist()))
    if unknown:
        raise ValueError(f"{case_id} : instances {unknown} sans nodule correspondant")
    c, v, overlap = contacts(lab, instances)
    index = {int(n) + 1: i for i, n in enumerate(nodule_id)}
    return ScanCandidates(case_id, scores, voxels, nodule_id, values[nodule_id + 1].astype(np.int64),
                          np.asarray(n_readers, np.int64), np.asarray(diameter_mm, float),
                          c, np.array([index[int(x)] for x in v], np.int64), overlap)


@dataclass
class ScanFroc:
    """Un scan lu avec une vérité : statut et score de détection des nodules, statut des candidats."""

    case_id: str
    sc: ScanCandidates
    status: np.ndarray          # (nodules,) REFERENCE, IGNORED_READERS, IGNORED_SIZE
    det_score: np.ndarray       # (nodules,) −inf : jamais détecté
    cand_status: np.ndarray     # (candidats,) 'fp', 'nodule' (touche une référence), 'ignore'

    @property
    def reference(self) -> np.ndarray:
        return self.status == REFERENCE

    @property
    def fp_scores(self) -> np.ndarray:
        return self.sc.scores[self.cand_status == "fp"]


def scan_froc(sc: ScanCandidates, min_readers: int = 1, ignored_as_fp: bool = False,
              min_voxels: int = MIN_LESION_VOXELS, coverage: float = DETECTION_COVERAGE) -> ScanFroc:
    """Vérité « nodules tracés par au moins `min_readers` lecteurs » appliquée à un scan."""
    agreed = sc.n_readers >= min_readers
    status = np.where(~agreed, IGNORED_READERS, np.where(sc.nodule_voxels < min_voxels, IGNORED_SIZE, REFERENCE))
    det = np.full(len(sc.nodule_id), -np.inf)
    for i in np.flatnonzero(status == REFERENCE):
        sel = sc.contact_nod == i
        det[i] = detection_score(sc.scores[sc.contact_cand[sel]], sc.contact_overlap[sel], sc.nodule_voxels[i],
                                 coverage)
    truth = agreed if ignored_as_fp else np.ones(len(sc.nodule_id), bool)
    touch_truth = np.zeros(len(sc.scores), bool)
    touch_truth[sc.contact_cand[truth[sc.contact_nod]]] = True
    touch_ref = np.zeros(len(sc.scores), bool)
    touch_ref[sc.contact_cand[(status == REFERENCE)[sc.contact_nod]]] = True
    cand_status = np.where(touch_ref, "nodule", np.where(touch_truth, "ignore", "fp"))
    return ScanFroc(sc.case_id, sc, status, det, cand_status)


# ---------------------------------------------------------------- ensemble des scans

class _Pooled:
    """Nodules de référence et faux positifs de tous les scans, avec le scan d'origine (poids du bootstrap)."""

    def __init__(self, scans: Sequence[ScanFroc]):
        self.case_ids = [s.case_id for s in scans]
        self.n_scans = len(scans)
        det, scan, diam, vox, fp, fp_scan = [], [], [], [], [], []
        c_nod, c_score, c_overlap, c_vox, offset = [], [], [], [], 0
        for k, s in enumerate(scans):
            ref = np.flatnonzero(s.reference)
            det.append(s.det_score[ref])
            scan.append(np.full(ref.size, k))
            diam.append(s.sc.diameter_mm[ref])
            vox.append(s.sc.nodule_voxels[ref])
            fp.append(s.fp_scores)
            fp_scan.append(np.full(s.fp_scores.size, k))
            pos = np.full(len(s.status), -1)
            pos[ref] = offset + np.arange(ref.size)
            keep = pos[s.sc.contact_nod] >= 0
            c_nod.append(pos[s.sc.contact_nod][keep])
            c_score.append(s.sc.scores[s.sc.contact_cand][keep])
            c_overlap.append(s.sc.contact_overlap[keep])
            c_vox.append(s.sc.voxels[s.sc.contact_cand][keep])
            offset += ref.size
        cat = lambda parts, dtype=float: np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)  # noqa: E731
        self.det, self.nod_scan, self.diam, self.vox = cat(det), cat(scan, int), cat(diam), cat(vox)
        self.classes = np.array([diameter_class(d) for d in self.diam], dtype=object)
        fp, fp_scan = cat(fp), cat(fp_scan, int)
        order = np.argsort(-fp, kind="stable")
        self.fp, self.fp_scan = fp[order], fp_scan[order]
        self.fp_group_end = np.searchsorted(-self.fp, -self.fp, side="right") - 1  # dernier indice des ex aequo
        self.c_nod, self.c_score = cat(c_nod, int), cat(c_score)
        self.c_overlap, self.c_vox = cat(c_overlap), cat(c_vox)

    def threshold(self, w: np.ndarray, rate: float) -> float:
        """Seuil s : candidats de score > s gardés, le plus bas possible avec au plus `rate` FP/scan."""
        if not self.fp.size:
            return -np.inf
        counts = np.cumsum(w[self.fp_scan])[self.fp_group_end]
        i = int(np.searchsorted(counts, rate * self.n_scans, side="right"))
        return float(self.fp[i]) if i < self.fp.size else -np.inf

    def stats(self, w: np.ndarray, rates: Sequence[float], operating: float) -> np.ndarray:
        """[sensibilité à chaque taux, moyenne, sensibilité par classe de diamètre au point de fonctionnement,
        Dice moyen des nodules détectés au point de fonctionnement] pour des poids de scans `w`."""
        wn = w[self.nod_scan].astype(float)
        den = wn.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            sens = [float((wn * (self.det > self.threshold(w, r))).sum() / den) for r in rates]
            thr = self.threshold(w, operating)
            found = self.det > thr
            per_class = [float((wn * found)[self.classes == c].sum() / wn[self.classes == c].sum())
                         for c, _, _ in DIAMETER_CLASSES]
            kept = self.c_score > thr
            inter = np.bincount(self.c_nod, weights=self.c_overlap * kept, minlength=self.det.size)
            pred = np.bincount(self.c_nod, weights=self.c_vox * kept, minlength=self.det.size)
            dice = 2 * inter / (self.vox + pred)
            dice_mean = float((wn * found * np.nan_to_num(dice)).sum() / (wn * found).sum())
        return np.array([*sens, float(np.mean(sens)), *per_class, dice_mean])


def _draws(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def _boot(pooled: _Pooled, rates, operating, n_boot, seed) -> tuple[np.ndarray, np.ndarray]:
    full = pooled.stats(np.ones(pooled.n_scans, np.int64), rates, operating)
    if not pooled.n_scans:
        return full, np.zeros((0, full.size))
    boot = np.stack([pooled.stats(np.bincount(d, minlength=pooled.n_scans), rates, operating)
                     for d in _draws(pooled.n_scans, n_boot, seed)])
    return full, boot


def froc_report(scans: Sequence[ScanFroc], fp_rates: Sequence[float] = FP_RATES, operating_fp: float = OPERATING_FP,
                n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Points FROC, sensibilité par diamètre et Dice des nodules détectés (point `operating_fp`), avec intervalles."""
    pooled = _Pooled(scans)
    full, boot = _boot(pooled, fp_rates, operating_fp, n_boot, seed)
    ci = [_ci(boot[:, j]) if len(boot) else (np.nan, np.nan) for j in range(full.size)]
    ones = np.ones(pooled.n_scans, np.int64)
    n_ref, nr = int(pooled.det.size), len(fp_rates)
    points = pd.DataFrame(
        [{"fp_par_scan": r, "sensibilite": full[j], "ic_bas": ci[j][0], "ic_haut": ci[j][1],
          "seuil_score": pooled.threshold(ones, r), "nodules": n_ref, "scans": pooled.n_scans}
         for j, r in enumerate(fp_rates)]
        + [{"fp_par_scan": "moyenne", "sensibilite": full[nr], "ic_bas": ci[nr][0], "ic_haut": ci[nr][1],
            "seuil_score": np.nan, "nodules": n_ref, "scans": pooled.n_scans}])
    diam = pd.DataFrame([{"classe": c, "fp_par_scan": operating_fp, "nodules": int((pooled.classes == c).sum()),
                          "sensibilite": full[nr + 1 + j], "ic_bas": ci[nr + 1 + j][0],
                          "ic_haut": ci[nr + 1 + j][1]} for j, (c, _, _) in enumerate(DIAMETER_CLASSES)])
    thr = pooled.threshold(ones, operating_fp)
    dice = {"fp_par_scan": operating_fp, "nodules_detectes": int((pooled.det > thr).sum()),
            "dice_moyen": full[-1], "ic_bas": ci[-1][0], "ic_haut": ci[-1][1]}
    return {"points": points, "diametres": diam, "dice": dice, "seuil_fonctionnement": thr,
            "scans": pooled.n_scans, "nodules": n_ref, "faux_positifs": int(pooled.fp.size)}


def froc_curve(scans: Sequence[ScanFroc]) -> pd.DataFrame:
    """Courbe complète : à chaque score distinct t, FP/scan et sensibilité des candidats de score ≥ t."""
    p = _Pooled(scans)
    det = np.sort(p.det[np.isfinite(p.det)])
    fp = np.sort(p.fp)
    t = np.unique(np.concatenate([det, fp]))[::-1]
    n_ref = max(p.det.size, 1)
    return pd.DataFrame({"seuil": t,
                         "fp_par_scan": (fp.size - np.searchsorted(fp, t, side="left")) / max(p.n_scans, 1),
                         "sensibilite": (det.size - np.searchsorted(det, t, side="left")) / n_ref})


def paired_difference(scans_a: Sequence[ScanFroc], scans_b: Sequence[ScanFroc], fp_rate: float = OPERATING_FP,
                      n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Écart de sensibilité b − a à `fp_rate` FP/scan entre deux vérités des mêmes scans (mêmes tirages).
    « Démontré » : l'intervalle à 95 % exclut 0."""
    a, b = _Pooled(scans_a), _Pooled(scans_b)
    if a.case_ids != b.case_ids:
        raise ValueError("les deux vérités ne portent pas sur les mêmes scans, dans le même ordre")
    rates = (fp_rate,)
    sa = a.stats(np.ones(a.n_scans, np.int64), rates, fp_rate)[0]
    sb = b.stats(np.ones(b.n_scans, np.int64), rates, fp_rate)[0]
    diffs = []
    for d in _draws(a.n_scans, n_boot, seed) if a.n_scans else []:
        w = np.bincount(d, minlength=a.n_scans)
        diffs.append(b.stats(w, rates, fp_rate)[0] - a.stats(w, rates, fp_rate)[0])
    lo, hi = _ci(np.asarray(diffs, float))
    return {"metrique": f"sensibilite_{fp_rate:g}fp", "n_scans": a.n_scans, "nodules_a": int(a.det.size),
            "nodules_b": int(b.det.size), "sensibilite_a": float(sa), "sensibilite_b": float(sb),
            "ecart": float(sb - sa), "ic_bas": lo, "ic_haut": hi, "demontre": bool(lo > 0 or hi < 0)}


# ---------------------------------------------------------------- tableaux par scan

def nodule_rows(s: ScanFroc, threshold: float) -> list[dict]:
    """Une ligne par nodule du scan ; `detecte` et `dice` au seuil de fonctionnement `threshold`."""
    sc, rows = s.sc, []
    for i, n in enumerate(sc.nodule_id):
        sel = sc.contact_nod == i
        kept = sel & (sc.scores[sc.contact_cand] > threshold)
        inter, pred = sc.contact_overlap[kept].sum(), sc.voxels[sc.contact_cand[kept]].sum()
        ref = s.status[i] == REFERENCE
        detected = bool(ref and s.det_score[i] > threshold)
        rows.append({"case_id": s.case_id, "nodule": int(n), "n_readers": int(sc.n_readers[i]),
                     "diameter_mm": float(sc.diameter_mm[i]), "classe": diameter_class(sc.diameter_mm[i]),
                     "voxels": int(sc.nodule_voxels[i]), "statut": s.status[i],
                     "couverture_max": float(sc.contact_overlap[sel].sum() / sc.nodule_voxels[i])
                     if sc.nodule_voxels[i] else 0.0,
                     "score_detection": float(s.det_score[i]) if np.isfinite(s.det_score[i]) else np.nan,
                     "detecte": detected,
                     "dice": float(2 * inter / (sc.nodule_voxels[i] + pred)) if detected else np.nan})
    return rows


def candidate_rows(s: ScanFroc, threshold: float) -> list[dict]:
    """Une ligne par candidat : score, volume, nodules touchés, statut, gardé au seuil de fonctionnement."""
    sc = s.sc
    return [{"case_id": s.case_id, "candidat": j, "score": float(sc.scores[j]), "voxels": int(sc.voxels[j]),
             "nodules_touches": ";".join(str(int(sc.nodule_id[i])) for i in sc.contact_nod[sc.contact_cand == j]),
             "statut": s.cand_status[j], "garde": bool(sc.scores[j] > threshold)} for j in range(len(sc.scores))]
