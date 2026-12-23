"""Figures et chiffres du rapport sur les données (docs/rapports/donnees/), à partir des statistiques par cas.

    python scripts/dataset_figures.py

Lit ce qui existe, sans rien recalculer sur les images :
- data/stats/<jeu>_cases.csv (produits par scripts/dataset_stats.py) ;
- data/processed/lidc/nodules.csv (nodules regroupés par pylidc) ;
- data/stats/msd_brain_partiel.json (intensités sur les premiers volumes téléchargés, tant que le jeu est incomplet) ;
- data/splits/*.csv, et data/splits/correspondance/msd_brain_brats2021.json (correspondance MSD Brain ↔ BraTS,
  T19g : comptes seulement).
Écrit docs/rapports/donnees/figures/*.pdf et docs/rapports/donnees/chiffres.json (agrégats seulement : rien qui
identifie un cas ne sort de data/).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from onco.data.lidc import CONSENSUS  # noqa: E402
from onco.paths import ROOT, SPLITS_DIR, data_dir, load_config  # noqa: E402

OUT = ROOT / "docs" / "rapports" / "donnees"
FIG = OUT / "figures"
SPLITS = ("train", "val", "test")
EXTERNE = "test_externe"
PETIT_MM = 6  # nodule « petit » : diamètre sous ce seuil (pointillé de la figure, première classe du tableau)
# Palette de référence (mode clair) : trois premiers emplacements, validés ensemble ; un découpage = une couleur.
COUL = {"train": "#257de0", "val": "#f47230", "test": "#00b894", "test_externe": "#8e5bd6", "non découpé": "#9c9c9c"}
TEXTE, TEXTE2, GRILLE = "#191919", "#666666", "#e0e0e0"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": TEXTE2, "axes.labelcolor": TEXTE, "xtick.color": TEXTE2,
    "ytick.color": TEXTE2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRILLE, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def q(s) -> dict:
    s = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
    if s.empty:
        return {}
    p = np.percentile(s, [0, 25, 50, 75, 100])
    return dict(n=int(len(s)), min=float(p[0]), q1=float(p[1]), mediane=float(p[2]), q3=float(p[3]), max=float(p[4]),
                moyenne=float(s.mean()))


def hist_splits(ax, df: pd.DataFrame, col: str, bins, log=False):
    for s in (*SPLITS, EXTERNE, "non découpé"):
        if not (df["split"] == s).any():
            continue
        v = pd.to_numeric(df.loc[df["split"] == s, col], errors="coerce").dropna()
        if log:
            v = np.log10(v[v > 0])
        ax.hist(v, bins=bins, density=True, histtype="step", lw=1.5, color=COUL[s], label=f"{s} (n={len(v)})")


def splits_summary() -> dict:
    out = {}
    for f in sorted(SPLITS_DIR.glob("*.csv")):
        df = pd.read_csv(f)
        out[f.stem] = {s: dict(cas=int((df["split"] == s).sum()), patients=int(df.loc[df["split"] == s, "patient_id"].nunique()))
                       for s in (*SPLITS, EXTERNE) if s in SPLITS or (df["split"] == s).any()}
        if "stratum" in df and (df["stratum"] == "msd_brain").any():  # BraTS : patients alignés sur MSD Brain
            out[f.stem]["patients_alignes_msd"] = int(df.loc[df["stratum"] == "msd_brain", "patient_id"].nunique())
        out[f.stem]["patients_plusieurs_cas"] = int((df.groupby("patient_id")["case_id"].nunique() > 1).sum())
    return out


def lidc(ch: dict) -> None:
    f = data_dir() / "stats" / "lidc_cases.csv"
    if not f.is_file():
        return
    cases = pd.read_csv(f)
    nod = pd.read_csv(data_dir() / "processed" / "lidc" / "nodules.csv").merge(
        pd.read_csv(SPLITS_DIR / "lidc.csv")[["case_id", "split"]], on="case_id", how="left")
    r = dict(scans=int(len(cases)), patients=int(cases["patient_id"].nunique()), nodules=int(len(nod)),
             scans_sans_nodule=int((cases["nodules"] == 0).sum()), contraste=float(cases["contrast_used"].mean()),
             epaisseur=q(cases["slice_thickness"]), pixel=q(cases["pixel_spacing"]), coupes=q(cases["n_slices"]),
             nodules_par_scan=q(cases["nodules"]), diametre=q(nod["diameter_mm"]), volume=q(nod["volume_mm3"]),
             malignite=q(nod["malignancy"]),
             lecteurs={int(k): int(v) for k, v in nod["n_readers"].value_counts().sort_index().items()},
             malignite_classes=dict(benin=int((nod["malignancy"] <= 2).sum()), indetermine=int((nod["malignancy"] == 3).sum()),
                                    suspect=int((nod["malignancy"] >= 4).sum())),
             diametre_classes={str(k): int(v) for k, v in pd.cut(nod["diameter_mm"], [0, PETIT_MM, 10, 20, 30, 100],
                                                                  labels=["<6", f"{PETIT_MM}-10", "10-20", "20-30", ">=30"]).value_counts().sort_index().items()},
             converties=int(cases["nx"].notna().sum()) if "nx" in cases else 0)
    if "nodule_fraction" in cases:
        r["fraction_nodule"] = q(cases["nodule_fraction"])
    ch["lidc"] = r

    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.0))
    hist_splits(axs[0], cases, "slice_thickness", bins=np.arange(0.5, 5.6, 0.25))
    axs[0].set_xlabel("épaisseur de coupe (mm)")
    axs[0].set_ylabel("densité")
    hist_splits(axs[1], cases, "n_slices", bins=30)
    axs[1].set_xlabel("coupes par scanner")
    for i, s in enumerate(SPLITS):
        v = cases.loc[cases["split"] == s, "nodules"].clip(upper=8).astype(int)
        axs[2].bar(np.arange(9) + (i - 1) * 0.27, 100 * np.bincount(v, minlength=9) / len(v), width=0.25, color=COUL[s], label=s)
    axs[2].set_xticks(range(9), [*map(str, range(8)), "8+"])
    axs[2].set_xlabel("nodules par scanner")
    axs[2].set_ylabel("% des scanners")
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=6.5, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.savefig(FIG / "lidc_scans.pdf")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.0))
    hist_splits(axs[0], nod, "diameter_mm", bins=np.arange(2, 52, 2))
    axs[0].set_xlabel("diamètre du nodule (mm)")
    axs[0].set_ylabel("densité")
    axs[0].axvline(PETIT_MM, color=TEXTE2, lw=0.8, ls="--")
    axs[0].text(PETIT_MM + 0.8, axs[0].get_ylim()[1] * 0.9, f"{PETIT_MM} mm", color=TEXTE2, fontsize=6.5)
    for i, s in enumerate(SPLITS):
        m = nod.loc[nod["split"] == s, "malignancy"].round().clip(1, 5)
        part = m.value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0)
        axs[1].bar(np.arange(1, 6) + (i - 1) * 0.27, 100 * part.values, width=0.25, color=COUL[s], label=s)
    axs[1].set_xlabel("malignité médiane (1 à 5)")
    axs[1].set_ylabel("% des nodules")
    lec = nod["n_readers"].clip(upper=5).value_counts().sort_index()
    axs[2].bar(lec.index, 100 * lec.values / lec.sum(), color="#257de0", width=0.6)
    axs[2].set_xticks([1, 2, 3, 4, 5], ["1", "2", "3", "4", "5+"])
    axs[2].set_xlabel("lecteurs ayant tracé le nodule")
    axs[2].set_ylabel("% des nodules")
    fig.legend(*axs[1].get_legend_handles_labels(), fontsize=6.5, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.savefig(FIG / "lidc_nodules.pdf")
    plt.close(fig)


def msd_partiel(ch: dict) -> None:
    f = data_dir() / "stats" / "msd_brain_partiel.json"
    if not f.is_file() or (data_dir() / "stats" / "msd_brain_cases.csv").is_file():
        return
    c = json.loads(f.read_text())["cases"]
    mods = ["FLAIR", "T1w", "T1gd", "T2w"]
    ch["msd_brain_partiel"] = dict(cas=len(c), formes=sorted({"x".join(map(str, x["shape"])) for x in c}),
                                   espacements=sorted({"x".join(f"{v:g}" for v in x["spacing"]) for x in c}),
                                   orientations=sorted({x["axcodes"] for x in c}),
                                   cerveau_ml=q([x["brain_ml"] for x in c]),
                                   intensites={m: dict(p1=q([x[m][0] for x in c]), p50=q([x[m][1] for x in c]),
                                                       p99=q([x[m][2] for x in c])) for m in mods})
    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    rng = np.random.default_rng(0)
    for i, m in enumerate(mods):
        for k, (nom, dx, coul) in enumerate((("médiane", -0.12, "#257de0"), ("99e centile", 0.12, "#f47230"))):
            v = [x[m][1 + k] for x in c]
            ax.scatter(i + dx + rng.uniform(-0.05, 0.05, len(v)), v, s=8, color=coul, label=nom if i == 0 else None)
    ax.set_xticks(range(4), mods)
    ax.set_ylabel("intensité dans le cerveau (u.a.)")
    ax.legend(fontsize=6.5)
    fig.savefig(FIG / "msd_brain_intensites.pdf")
    plt.close(fig)


def geometrie(df: pd.DataFrame) -> dict:
    """Forme des volumes (nx × ny × nz), taille des voxels, orientation et nombre de canaux, sur tous les cas."""
    return dict(formes=sorted(df["shape"].dropna().astype(str).unique().tolist()), nx=q(df["nx"]), ny=q(df["ny"]),
                nz=q(df["nz"]), sx=q(df["sx"]), sz=q(df["sz"]),
                orientations=sorted(df["axcodes"].dropna().astype(str).unique().tolist()),
                canaux=sorted(int(c) for c in df["channels"].dropna().unique()))


def brats_correspondance(ch: dict) -> None:
    """Table de correspondance BraTS 2023 GLI ↔ éditions antérieures : centres d'origine et cas présents en 2017.
    Seulement des comptes : ni identifiant de cas ni identifiant local ne sort de data/."""
    tables = sorted((data_dir() / "raw" / "brats2021").glob("*Mapping*.xlsx"))
    if not tables:
        return
    t = pd.read_excel(tables[0])
    t = t[t["BraTS2021"].notna()]
    site = next(c for c in t.columns if c.startswith("Site No"))
    par_site = t[site].value_counts()
    ch["brats_correspondance"] = dict(cas=int(len(t)), sites=int(par_site.size), site_max=int(par_site.max()),
                                      site_min=int(par_site.min()), avec_2017=int(t["BraTS2017"].notna().sum()))
    c = ch["brats_correspondance"]
    cohorte = next((col for col in t.columns if col.startswith("Cohort")), None)
    if cohorte:
        c["cohortes"] = {str(k): int(v) for k, v in t[cohorte].value_counts().items()}
    # Centres : numéros anonymes de la table (pas d'identifiant de cas). Sert à un test externe par centre laissé de côté.
    c["cas_par_site"] = {str(int(k)): int(v) for k, v in par_site.items()}
    # Cas déjà présents dans une édition antérieure (2017 à 2020), par centre : un centre à 0 n'a aucun cas commun
    # avec MSD Task01 (tiré de BraTS 2016-2017), donc il peut tester sans fuite un modèle entraîné sur MSD.
    anciennes = [col for col in ("BraTS2017", "BraTS2018", "BraTS2019", "BraTS2020") if col in t.columns]
    if anciennes:
        avant = t[anciennes].notna().any(axis=1)
        c["cas_anterieurs_par_site"] = {str(int(k)): int(v) for k, v in avant.groupby(t[site]).sum().items()}
    # Tumeur par groupe de centres (deux plus gros centres, puis le reste), pour juger d'un décalage entre centres.
    f = data_dir() / "stats" / "brats2021_cases.csv"
    if f.is_file():
        df = pd.read_csv(f).merge(t[["BraTS2023", site]], left_on="case_id", right_on="BraTS2023", how="inner")
        grands = [int(k) for k in par_site.index[:2]]
        df["groupe"] = df[site].map(lambda s: f"site {int(s)}" if int(s) in grands else "autres sites")
        c["par_groupe_de_sites"] = {
            g: dict(cas=int(len(d)), **{f"{r}_ml": q(d[f"{r}_ml"]) for r in ("WT", "TC", "ET")},
                    ET_absent=int((d["ET_ml"] == 0).sum()))
            for g, d in df.groupby("groupe")}


def msd_brats(ch: dict) -> None:
    """Résumé de la correspondance MSD Brain ↔ BraTS (scripts/match_msd_brats.py), sans la liste des sujets."""
    f = SPLITS_DIR / "correspondance" / "msd_brain_brats2021.json"
    if f.is_file():
        ch["msd_brats"] = {k: v for k, v in json.loads(f.read_text()).items() if not k.endswith("_liste")}


def msd_index(ch: dict) -> None:
    """dataset.json des tâches MSD : cas annotés et cas publiés sans label (imagesTs), tels que le jeu les déclare."""
    for name, task in (("msd_brain", "Task01_BrainTumour"), ("msd_liver", "Task03_Liver")):
        f = data_dir() / "raw" / "msd" / task / "dataset.json"
        if f.is_file():
            meta = json.loads(f.read_text())
            ch.setdefault("msd_index", {})[name] = dict(annotes=int(meta["numTraining"]), sans_label=int(meta["numTest"]))


def msd_complet(ch: dict, name: str, regions: list[str]) -> None:
    f = data_dir() / "stats" / f"{name}_cases.csv"
    if not f.is_file():
        return
    df = pd.read_csv(f)
    split = SPLITS_DIR / f"{name}.csv"
    if split.is_file():
        df = df.drop(columns=["split"], errors="ignore").merge(pd.read_csv(split)[["case_id", "split"]], on="case_id", how="left")
    df["split"] = df["split"].fillna("non découpé") if "split" in df else "non découpé"
    r = dict(cas=int(len(df)))
    for reg in regions:
        frac = pd.to_numeric(df[f"{reg}_fraction"], errors="coerce")
        r[reg] = dict(volume_ml=q(df[f"{reg}_ml"]), fraction=q(frac),
                      lesions=q(df[f"{reg}_lesions"]) if f"{reg}_lesions" in df else {},
                      vides=int((pd.to_numeric(df[f"{reg}_ml"], errors="coerce") == 0).sum()),
                      un_voxel_sur=q(1 / frac[frac > 0]))
    ch[name] = r
    ch.setdefault("geometrie", {})[name] = geometrie(df)
    fig, axs = plt.subplots(1, len(regions), figsize=(2.1 * len(regions), 2.0), squeeze=False)
    for ax, reg in zip(axs[0], regions):
        hist_splits(ax, df, f"{reg}_ml", bins=25, log=True)
        ax.set_xlabel(f"{reg.replace('_', ' ')}\nlog10 volume (mL)")  # deux lignes : libellés voisins sans chevauchement
    axs[0][0].set_ylabel("densité")
    axs[0][0].legend(fontsize=6.5)
    fig.savefig(FIG / f"{name}_volumes.pdf")
    plt.close(fig)


def f(v, d: int = 0) -> str:
    """Nombre au format français pour LaTeX (espace fine des milliers, virgule décimale)."""
    return f"{v:,.{d}f}".replace(",", "\\,").replace(".", "{,}")


def mq(s: dict, d: int = 1) -> str:
    return f"{f(s['mediane'], d)} [{f(s['q1'], d)} ; {f(s['q3'], d)}]" if s else "--"


def tabular(cols: str, head: str, rows: list[str]) -> list[str]:
    return [f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}", "\\toprule", head + " \\\\", "\\midrule", *rows, "\\bottomrule",
            "\\end{tabular}"]


def write_tex(ch: dict) -> None:
    """docs/rapports/donnees/genere.tex : drapeaux (jeux disponibles), macros et tableaux tirés de chiffres.json."""
    out = ["% Généré par scripts/dataset_figures.py : ne pas modifier à la main.", ""]
    for key, flag in (("lidc", "lidc"), ("msd_brain_partiel", "msdpartiel"), ("msd_brain", "msdbrain"),
                      ("msd_liver", "msdliver"), ("brats2021", "brats"), ("brats_correspondance", "bratscorr"), ("msd_brats", "msdbrats")):
        out += [f"\\newif\\if{flag}", f"\\{flag}{'true' if key in ch else 'false'}"]
    rows = []
    for ds, sp in ch["splits"].items():
        rows.append(f"\\texttt{{{ds.replace('_', chr(92) + '_')}}} & " + " & ".join(
            f"{f(sp[s]['cas'])} / {f(sp[s]['patients'])}" if s in sp else "--" for s in (*SPLITS, EXTERNE))
            + " \\\\")
    out += ["", "\\newcommand{\\tableSplits}{%",
            *tabular("lrrrr", "Jeu & Train (cas / patients) & Val & Test & Test externe", rows), "}"]
    # Patients par ensemble, un nombre par macro : \\splitMsdBrainVal, \\splitLidcTest, \\splitMsdLiverPatients…
    for ds, sp in ch["splits"].items():
        # brats2021 → Brats : pas de chiffre dans un nom de macro
        nom = "".join(x.capitalize() for x in ds.split("_") if x).rstrip("0123456789")
        out += [f"\\newcommand{{\\split{nom}{s.capitalize()}}}{{{f(sp[s]['patients'])}}}" for s in SPLITS]
        out.append(f"\\newcommand{{\\split{nom}Patients}}{{{f(sum(sp[s]['patients'] for s in SPLITS))}}}")
        out.append(f"\\newcommand{{\\split{nom}PatientsPlusieursCas}}{{{f(sp.get('patients_plusieurs_cas', 0))}}}")
        if EXTERNE in sp:  # \\splitBratsTestExterne (patients), \\splitBratsTestExterneCas, \\splitBratsCasInternes
            out += [f"\\newcommand{{\\split{nom}TestExterne}}{{{f(sp[EXTERNE]['patients'])}}}",
                    f"\\newcommand{{\\split{nom}TestExterneCas}}{{{f(sp[EXTERNE]['cas'])}}}",
                    f"\\newcommand{{\\split{nom}CasInternes}}{{{f(sum(sp[s]['cas'] for s in SPLITS))}}}"]
        if "patients_alignes_msd" in sp:
            out.append(f"\\newcommand{{\\split{nom}AlignesMsd}}{{{f(sp['patients_alignes_msd'])}}}")
    ratios = load_config("data")["splits"]["ratios"]
    out += [f"\\newcommand{{\\splitProportions}}{{{'/'.join(f(100 * ratios[s]) for s in SPLITS)}}}",
            f"\\newcommand{{\\lidcConsensus}}{{{f(100 * CONSENSUS)}}}"]
    fois = " $\\times$ "
    for ds, nom in (("msd_brain", "MsdBrain"), ("msd_liver", "MsdLiver"), ("brats2021", "Brats")):
        g = ch.get("geometrie", {}).get(ds)
        if not g:
            continue
        forme = (", ".join(x.replace("x", fois) for x in g["formes"]) if len(g["formes"]) <= 2 else
                 f"{f(g['nx']['min'])}{fois}{f(g['ny']['min'])}{fois}({f(g['nz']['min'])} à {f(g['nz']['max'])})"
                 if g["nx"]["min"] == g["nx"]["max"] and g["ny"]["min"] == g["ny"]["max"] else "variable")
        out += ["", f"\\newcommand{{\\geo{nom}Forme}}{{{forme}}}",
                f"\\newcommand{{\\geo{nom}Orient}}{{{', '.join(g['orientations'])}}}",
                f"\\newcommand{{\\geo{nom}Canaux}}{{{', '.join(map(str, g['canaux']))}}}",
                f"\\newcommand{{\\geo{nom}Coupes}}{{{mq(g['nz'], 0)}}}",
                f"\\newcommand{{\\geo{nom}PixelMin}}{{{f(g['sx']['min'], 2)}}}",
                f"\\newcommand{{\\geo{nom}PixelMax}}{{{f(g['sx']['max'], 2)}}}",
                f"\\newcommand{{\\geo{nom}EpaisseurMin}}{{{f(g['sz']['min'], 2)}}}",
                f"\\newcommand{{\\geo{nom}EpaisseurMax}}{{{f(g['sz']['max'], 2)}}}"]
    # Déséquilibre : cas sans la région, et « un voxel sur N » (médiane par cas, cas où la région existe)
    for ds, nom, regs in (("msd_brain", "MsdBrain", ("WT", "TC", "ET")), ("msd_liver", "MsdLiver", ("tumeur",)),
                          ("brats2021", "Brats", ("WT", "TC", "ET"))):
        if ds not in ch:
            continue
        for reg in regs:
            v = ch[ds].get(reg, {})
            tag = reg.capitalize() if reg != reg.upper() else reg
            if "vides" in v:
                out.append(f"\\newcommand{{\\vide{nom}{tag}}}{{{f(v['vides'])}}}")
            if v.get("un_voxel_sur"):
                out.append(f"\\newcommand{{\\unSur{nom}{tag}}}{{{f(v['un_voxel_sur']['mediane'])}}}")
    for ds, nom in (("msd_brain", "MsdBrain"), ("msd_liver", "MsdLiver")):
        if ds in ch.get("msd_index", {}):
            i = ch["msd_index"][ds]
            out += [f"\\newcommand{{\\annotes{nom}}}{{{f(i['annotes'])}}}",
                    f"\\newcommand{{\\sansLabel{nom}}}{{{f(i['sans_label'])}}}",
                    f"\\newcommand{{\\publies{nom}}}{{{f(i['annotes'] + i['sans_label'])}}}"]
    if "brats_correspondance" in ch:
        c = ch["brats_correspondance"]
        out += ["", f"\\newcommand{{\\bratsSites}}{{{f(c['sites'])}}}",
                f"\\newcommand{{\\bratsSiteMax}}{{{f(c['site_max'])}}}",
                f"\\newcommand{{\\bratsSiteMin}}{{{f(c['site_min'])}}}",
                f"\\newcommand{{\\bratsSitePart}}{{{f(100 * c['site_max'] / c['cas'])}}}",
                f"\\newcommand{{\\bratsAvecDeuxMilleDixSept}}{{{f(c['avec_2017'])}}}"]
    if "msd_brats" in ch:  # correspondance MSD Brain ↔ BraTS (T19g) : \\corrIdentique, \\corrSujetsPlusieursSplits…
        c = ch["msd_brats"]
        li, t = c["liens"], c.get("table_brats2023", {})
        m = dict(corrIdentique=li["identique"], corrMemeExamen=li["meme_examen"], corrMemePatient=li["meme_patient"],
                 corrAmbigu=li["ambigu"], corrAbsent=li["absent"], corrCasMsdLies=c["cas_msd_lies"],
                 corrCasBratsMemeExamen=c["cas_brats_meme_examen"], corrSujetsMsd=c["sujets_avec_msd"],
                 corrSujetsMsdBrats=c["sujets_msd_et_brats"], corrSujetsMsdSeul=c["sujets_msd_seul"],
                 corrSujetsPlusieursCas=c["sujets_plusieurs_cas_msd"],
                 corrCasSujetsPlusieursCas=c["cas_msd_dans_sujets_a_plusieurs_cas"],
                 corrSujetsPlusieursSplits=c["sujets_msd_dans_plusieurs_splits"],
                 corrCouplesDifferents=c["calibrage"]["couples_patients_differents"])
        out += [""] + [f"\\newcommand{{\\{k}}}{{{f(v)}}}" for k, v in m.items()]
        r = dict(corrRMaxDifferents=c["calibrage"]["r_max_patients_differents"], corrRPatient=c["seuils"]["r_patient"],
                 corrRExamen=c["seuils"]["r_examen"], corrRAmbigu=c["seuils"]["r_ambigu"],
                 corrRSecondExamenMin=c["calibrage"]["r_meme_patient_000_001"]["min"],
                 corrRSecondExamenMax=c["calibrage"]["r_meme_patient_000_001"]["max"])
        out += [f"\\newcommand{{\\{k}}}{{{f(v, 3)}}}" for k, v in r.items()]
        if t:
            out += [f"\\newcommand{{\\corrIdDeuxMilleDixSeptRetrouves}}{{{f(t['cas_avec_id_2017_retrouves_dans_msd'])}}}",
                    f"\\newcommand{{\\corrSansIdDeuxMilleDixSept}}{{{f(t['cas_meme_examen_sans_id_2017'])}}}",
                    f"\\newcommand{{\\corrCentreDixHuit}}{{{f(t['patients_lies_au_centre_18'])}}}"]
    if "lidc" in ch:
        r = ch["lidc"]
        m = dict(lidcScans=f(r["scans"]), lidcPatients=f(r["patients"]), lidcNodules=f(r["nodules"]),
                 lidcSansNodule=f(r["scans_sans_nodule"]), lidcContraste=f(100 * r["contraste"]),
                 lidcPetits=f(r["diametre_classes"].get("<6", 0)), lidcGros=f(r["diametre_classes"].get(">=30", 0)),
                 lidcBenin=f(r["malignite_classes"]["benin"]), lidcIndet=f(r["malignite_classes"]["indetermine"]),
                 lidcSuspect=f(r["malignite_classes"]["suspect"]), lidcUnLecteur=f(r["lecteurs"].get("1", 0)),
                 lidcQuatre=f(sum(v for k, v in r["lecteurs"].items() if int(k) >= 4)),
                 lidcConverties=f(r["converties"]), lidcSeuilPetit=f(PETIT_MM), lidcDiamMed=f(r["diametre"]["mediane"], 1),
                 geoLidcEpaisseurMin=f(r["epaisseur"]["min"], 1), geoLidcEpaisseurMax=f(r["epaisseur"]["max"], 1))
        out += ["", *[f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]]
        rows = [f"épaisseur de coupe (mm) & {mq(r['epaisseur'], 2)} & {f(r['epaisseur']['min'], 2)} -- {f(r['epaisseur']['max'], 1)} \\\\",
                f"pixel (mm) & {mq(r['pixel'], 2)} & {f(r['pixel']['min'], 2)} -- {f(r['pixel']['max'], 2)} \\\\",
                f"coupes par scanner & {mq(r['coupes'], 0)} & {f(r['coupes']['min'])} -- {f(r['coupes']['max'])} \\\\",
                f"nodules par scanner & {mq(r['nodules_par_scan'], 0)} & {f(r['nodules_par_scan']['min'])} -- {f(r['nodules_par_scan']['max'])} \\\\",
                f"diamètre d'un nodule (mm) & {mq(r['diametre'], 1)} & {f(r['diametre']['min'], 1)} -- {f(r['diametre']['max'], 1)} \\\\",
                f"volume d'un nodule (mm³) & {mq(r['volume'], 0)} & {f(r['volume']['min'])} -- {f(r['volume']['max'])} \\\\",
                f"malignité médiane (1 à 5) & {mq(r['malignite'], 1)} & {f(r['malignite']['min'])} -- {f(r['malignite']['max'])} \\\\"]
        out += ["\\newcommand{\\tableLidc}{%", *tabular("lll", "Variable & médiane [Q1 ; Q3] & min -- max", rows), "}"]
        bornes = {"<6": f"$<$ {PETIT_MM}", f"{PETIT_MM}-10": f"{PETIT_MM} -- 10", "10-20": "10 -- 20", "20-30": "20 -- 30", ">=30": "$\\geq$ 30"}
        rows = [f"{bornes.get(k, k)} & {f(v)} & {f(100 * v / r['nodules'], 1)} \\\\" for k, v in r["diametre_classes"].items()]
        out += ["\\newcommand{\\tableLidcDiam}{%", *tabular("lrr", "Diamètre (mm) & Nodules & \\%", rows), "}"]
    if "msd_brain_partiel" in ch:
        p = ch["msd_brain_partiel"]
        rows = [f"{m} & {mq(v['p1'], 0)} & {mq(v['p50'], 0)} & {mq(v['p99'], 0)} \\\\" for m, v in p["intensites"].items()]
        out += ["", f"\\newcommand{{\\msdpCas}}{{{p['cas']}}}",
                "\\newcommand{\\msdpForme}{" + ", ".join(x.replace("x", "$\\times$") for x in p["formes"]) + "}",
                "\\newcommand{\\msdpEsp}{" + ", ".join(x.replace("x", "$\\times$") for x in p["espacements"]) + "}",
                f"\\newcommand{{\\msdpOrient}}{{{', '.join(p['orientations'])}}}",
                f"\\newcommand{{\\msdpCerveau}}{{{mq(p['cerveau_ml'], 0)}}}",
                "\\newcommand{\\tableMsdPartiel}{%",
                *tabular("lrrr", "Séquence & 1er centile & médiane & 99e centile", rows), "}"]
    for ds, macro in (("msd_brain", "MsdBrain"), ("msd_liver", "MsdLiver"), ("brats2021", "Brats")):
        if ds not in ch:
            continue
        r = ch[ds]
        rows = [f"{reg.replace('_', ' ')} & {mq(v['volume_ml'], 1)} & {mq({k: 100 * x if isinstance(x, float) else x for k, x in v['fraction'].items()}, 2)} & "
                f"{mq(v['lesions'], 0) if v['lesions'] else '--'} \\\\" for reg, v in r.items() if isinstance(v, dict)]
        out += ["", f"\\newcommand{{\\cas{macro}}}{{{f(r['cas'])}}}", f"\\newcommand{{\\table{macro}}}{{%",
                *tabular("llll", "Région & volume (mL) & part du volume (\\%) & lésions connexes", rows), "}"]
    (OUT / "genere.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    ch = dict(splits=splits_summary())
    lidc(ch)
    msd_partiel(ch)
    msd_complet(ch, "msd_brain", ["WT", "TC", "ET"])
    msd_complet(ch, "msd_liver", ["foie_et_tumeur", "tumeur"])
    msd_complet(ch, "brats2021", ["WT", "TC", "ET"])
    brats_correspondance(ch)
    msd_index(ch)
    msd_brats(ch)
    (OUT / "chiffres.json").write_text(json.dumps(ch, indent=1, ensure_ascii=False), encoding="utf-8")
    write_tex(json.loads(json.dumps(ch)))  # clés en texte, comme dans chiffres.json
    print("jeux :", ", ".join(k for k in ch if k not in ("splits", "geometrie", "msd_index")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
