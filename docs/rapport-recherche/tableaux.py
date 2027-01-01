"""Tableaux et chiffres du rapport de recherche : python3 tableaux.py [--donnees DOSSIER].

--donnees : dossier qui contient experiments/ et data/stats/ (hors git). Par défaut, la racine du dépôt.
Les fichiers suivis par git (docs/, configs/, data/splits/) se lisent toujours dans le dépôt du rapport.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from statistics import median

from commun import ICI, finir, lire_csv, lire_json, macro, nombre, pourcent, tableau, tex

DEPOT = ICI.parents[1]
SPLITS = DEPOT / "data" / "splits"
DOCS = DEPOT / "docs"
NOMS_SPLITS = {"train": "entraînement", "val": "validation", "test": "test interne",
               "test_externe": "test externe (centre 18)"}
JEUX = {"brats2021": "BraTS 2021", "msd_brain": "MSD Brain", "msd_liver": "MSD Liver", "lidc": "LIDC-IDRI"}
ESSAIS = {"essai-local-t19d": "TdixNeuf", "essai-brats-l1": "Lun", "essai-brats-l4": "Lquatre"}


def chercher(chemin: Path, motif: str) -> tuple[str, ...]:
    """Groupes du motif dans un document (espaces et retours à la ligne équivalents). Erreur s'il manque."""
    texte = re.sub(r"\s+", " ", chemin.read_text(encoding="utf-8"))
    trouve = re.search(motif, texte)
    if trouve is None:
        raise KeyError(f"« {motif} » absent de {chemin.name} : document modifié, relire le rapport")
    return trouve.groups()


def reglage(chemin: Path, cle: str) -> str:
    """Valeur d'une clé d'un YAML simple (valeur sur la ligne, ou liste à puces sur les lignes suivantes)."""
    lignes = chemin.read_text(encoding="utf-8").splitlines()
    for i, ligne in enumerate(lignes):
        trouve = re.match(rf"\s*{re.escape(cle)}:\s*([^#]*)", ligne)
        if trouve:
            valeur = trouve.group(1).strip()
            if valeur:
                return valeur.strip("[]")
            puces = []
            for suite in lignes[i + 1:]:
                puce = re.match(r"\s*- (.+)", suite)
                if not puce:
                    break
                puces.append(puce.group(1).strip())
            if puces:
                return ", ".join(puces)
    raise KeyError(f"réglage {cle} absent de {chemin}")


def decoupages() -> dict[str, dict]:
    infos = {jeu: lire_json(SPLITS / f"{jeu}.json") for jeu in JEUX}
    lignes = []
    for jeu, nom in JEUX.items():
        for split, effectif in infos[jeu]["per_split"].items():
            lignes.append([nom, NOMS_SPLITS[split], nombre(effectif["patients"]), nombre(effectif["cases"]),
                           pourcent(effectif["cases"] / infos[jeu]["cases"])])
    tableau("decoupages", "llrrr", ["Jeu", "Ensemble", "Patients", "Cas", "Part des cas"], lignes,
            "Découpages par patient, fixés avant tout vrai entraînement (celui de BraTS, après les essais). MSD ne publie pas d'identifiant de patient : "
            "un cas y est compté comme un patient, ce qui est faux pour une partie de MSD Brain "
            r"(tableau~\ref{tab:fuite}).",
            "data/splits/brats2021.json, msd_brain.json, msd_liver.json, lidc.json")
    brats = infos["brats2021"]
    externe = brats["per_split"]["test_externe"]
    for nom, split in (("Train", "train"), ("Val", "val"), ("Test", "test"), ("Externe", "test_externe")):
        macro(f"brats{nom}", nombre(brats["per_split"][split]["cases"]))
    macro("bratsCas", nombre(brats["cases"]))
    macro("bratsPatients", nombre(brats["patients"]))
    macro("bratsExternePatients", nombre(externe["patients"]))
    macro("bratsExterneSeconds", nombre(externe["cases"] - externe["patients"]))
    macro("bratsExternePart", pourcent(externe["cases"] / brats["cases"], 0))
    macro("bratsInternes", nombre(brats["cases"] - externe["cases"]))
    macro("bratsAlignes", nombre(brats["patients_alignes_msd_brain"]))
    macro("empreinteSplit", brats["split_digest"])
    macro("graineSplit", str(brats["seed"]))
    macro("msdBrainCas", nombre(infos["msd_brain"]["cases"]))
    macro("foieCas", nombre(infos["msd_liver"]["cases"]))
    foie = infos["msd_liver"]["per_split"]
    macro("foieTest", nombre(foie["test"]["cases"]))
    macro("foieTrainVal", nombre(foie["train"]["cases"] + foie["val"]["cases"]))
    macro("lidcScans", nombre(infos["lidc"]["cases"]))
    macro("lidcPatients", nombre(infos["lidc"]["patients"]))
    seconds = Counter(c["split"] for c in lire_csv(SPLITS / "brats2021.csv") if not c["case_id"].endswith("-000"))
    if set(seconds) != {"test_externe"}:
        raise ValueError("des seconds examens BraTS ne sont plus tous au centre 18 : relire le rapport")
    return infos


def _lesions(lignes: list[dict[str, str]], region: str) -> tuple[str, str, str]:
    """Volume médian (mL), un voxel sur N (médiane des cas où la région existe), cas sans la région."""
    volumes = [float(c[f"{region}_ml"]) for c in lignes]
    parts = [float(c[f"{region}_fraction"]) for c in lignes]
    return nombre(median(volumes), 1), nombre(median(1 / p for p in parts if p > 0)), nombre(sum(v == 0 for v in volumes))


def jeux(donnees: Path, infos: dict[str, dict]) -> None:
    stats = {jeu: lire_csv(donnees / "data" / "stats" / f"{jeu}_cases.csv") for jeu in JEUX}
    for jeu, cas in stats.items():
        if len(cas) != infos[jeu]["cases"]:
            raise ValueError(f"{jeu} : {len(cas)} cas dans les statistiques, {infos[jeu]['cases']} dans le split")
    lignes = []
    for jeu, region, nom in (("brats2021", "WT", "tumeur entière (WT)"), ("brats2021", "TC", "cœur tumoral (TC)"),
                             ("brats2021", "ET", "tumeur rehaussée (ET)"), ("msd_brain", "WT", "tumeur entière (WT)"),
                             ("msd_brain", "ET", "tumeur rehaussée (ET)"), ("msd_liver", "tumeur", "tumeur du foie")):
        lignes.append([JEUX[jeu], nom, nombre(len(stats[jeu])), *_lesions(stats[jeu], region)])
    tableau("lesions", "llrrrr", ["Jeu", "Région", "Cas", "Volume médian (mL)", "1 voxel sur", "Cas sans la région"],
            lignes, "Taille et rareté des tumeurs. « 1 voxel sur N » : part du volume occupée par la région, médiane "
            "des cas où elle existe. Volume médian : sur tous les cas. "
            "LIDC n'y est pas : ses images manquent encore.",
            "data/stats/brats2021_cases.csv, msd_brain_cases.csv, msd_liver_cases.csv (hors git)")
    macro("bratsSansET", lignes[2][5])
    macro("bratsVoxelET", lignes[2][4])
    macro("foieSansTumeur", lignes[5][5])
    macro("foieVoxelTumeur", lignes[5][4])
    coupes = [int(float(c["nz"])) for c in stats["msd_liver"]]
    macro("foieCoupesMin", nombre(min(coupes)))
    macro("foieCoupesMax", nombre(max(coupes)))
    macro("lidcImages", nombre(sum(bool(c["shape"]) for c in stats["lidc"])))

    split = {c["case_id"]: c["split"] for c in lire_csv(SPLITS / "brats2021.csv")}
    par_split = {s: [c for c in stats["brats2021"] if split[c["case_id"]] == s] for s in NOMS_SPLITS}
    lignes = []
    for s, cas in par_split.items():
        med = {r: _lesions(cas, r) for r in ("WT", "TC", "ET")}
        lignes.append([NOMS_SPLITS[s], nombre(len(cas)), *(med[r][0] for r in med), med["TC"][2], med["ET"][2]])
    tableau("centre", "lrrrrrr", ["Ensemble", "Cas", "WT (mL)", "TC (mL)", "ET (mL)", "Sans TC", "Sans ET"], lignes,
            "BraTS : volume médian des trois régions et cas où une région est absente, par ensemble.",
            "data/splits/brats2021.csv ; data/stats/brats2021_cases.csv (hors git)")
    macro("wtExterne", lignes[3][2])
    macro("wtTest", lignes[2][2])
    macro("tcExterne", lignes[3][3])
    macro("tcTest", lignes[2][3])
    macro("testSansET", lignes[2][6])
    macro("externeSansET", lignes[3][6])


def lidc() -> None:
    doc = DOCS / "stats" / "lidc.md"
    (total,) = chercher(doc, r"lecteurs différents\) : (\d+)\.")
    (detail,) = chercher(doc, r"Lecteurs par nodule : ([^.]+)\.")
    comptes = {int(k): int(n) for k, n in re.findall(r"(\d+) : (\d+) \(", detail)}
    if sum(comptes.values()) != int(total):
        raise ValueError("LIDC : les nodules par nombre de lecteurs ne font pas le total")
    lignes = [[f"{k} lecteur{'s' if k > 1 else ''}", nombre(comptes[k]), pourcent(comptes[k] / int(total), 0),
               nombre(sum(n for m, n in comptes.items() if m >= k))] for k in (1, 2, 3, 4)]
    plus = sum(n for k, n in comptes.items() if k > 4)
    lignes.append(["plus de 4 (nodules voisins fusionnés)", nombre(plus), pourcent(plus / int(total)), nombre(plus)])
    tableau("lidc", "lrrr", ["Nodule tracé par", "Nodules", "Part", "Retenus avec ce seuil"], lignes,
            "LIDC : accord entre radiologues. « Retenus avec ce seuil » : nodules tracés par au moins ce nombre de "
            "lecteurs, donc la vérité que P5 fait varier (seuils 1, 2 et 3).", "docs/stats/lidc.md")
    macro("lidcNodules", nombre(int(total)))
    macro("lidcUnLecteur", lignes[0][2])
    macro("lidcFusionnes", nombre(plus))
    (diametre,) = chercher(doc, r"diamètre \(mm\) \| ([\d.]+) ")
    macro("lidcDiametre", nombre(float(diametre), 1))
    (sans,) = chercher(doc, r"Scans sans nodule annoté : (\d+)")
    macro("lidcSansNodule", nombre(int(sans)))


def fuite() -> None:
    dossier = SPLITS / "correspondance"
    corr = lire_json(dossier / "msd_brain_brats2021.json")
    regles = {"identique": ("même examen, même masque", r"$r \geq 0{,}999$, mêmes voxels par label"),
              "meme_examen": ("même examen, masque repris", r"$r \geq 0{,}999$, masque différent"),
              "meme_patient": ("même patient, autre examen", r"$0{,}95 \leq r < 0{,}999$"),
              "ambigu": ("ambigu, lien non retenu", r"$0{,}93 \leq r < 0{,}95$"),
              "absent": ("pas de correspondant trouvé", r"$r < 0{,}93$")}
    if corr["seuils"] != {"r_examen": 0.999, "r_patient": 0.95, "r_ambigu": 0.93}:
        raise ValueError("seuils de correspondance modifiés : corriger les règles du tableau")
    lignes = [[nom, regle, nombre(corr["liens"][lien]), pourcent(corr["liens"][lien] / corr["cas_msd"])]
              for lien, (nom, regle) in regles.items()]
    tableau("liens", r"L{4.6cm}L{6.2cm}rr", ["Lien avec BraTS", "Règle", "Cas MSD Brain", "Part"], lignes,
            "Recherche de chaque cas MSD Brain dans BraTS. $r$ : corrélation entre les deux images FLAIR.",
            "data/splits/correspondance/msd_brain_brats2021.json")
    macro("fuiteLies", nombre(corr["cas_msd_lies"]))
    macro("fuiteLiesPart", pourcent(corr["cas_msd_lies"] / corr["cas_msd"], 0))
    macro("fuiteExamens", nombre(corr["cas_brats_meme_examen"]))
    macro("fuiteAmbigus", nombre(corr["liens"]["ambigu"]))
    macro("fuiteAbsents", nombre(corr["liens"]["absent"]))
    macro("fuiteRMax", nombre(corr["calibrage"]["r_max_patients_differents"], 3))
    macro("fuiteCouples", nombre(corr["calibrage"]["couples_patients_differents"]))
    macro("fuiteRSecondMin", nombre(corr["calibrage"]["r_meme_patient_000_001"]["min"], 2))
    macro("fuiteRSecondMax", nombre(corr["calibrage"]["r_meme_patient_000_001"]["max"], 2))

    sujets = lire_csv(dossier / "sujets.csv")
    externes = {c["patient_id"] for c in lire_csv(SPLITS / "brats2021.csv") if c["split"] == "test_externe"}
    if any(set(s["brats_patients"].split()) & externes for s in sujets):
        raise ValueError("un patient de MSD Brain est au centre 18 : le test externe n'est plus indépendant")
    repartis = Counter(frozenset(s["msd_splits"].split()) for s in sujets)
    cas = {"un seul ensemble": [k for k in repartis if len(k) == 1],
           "entraînement et test": [frozenset({"train", "test"})],
           "entraînement et validation": [frozenset({"train", "val"})],
           "validation et test": [frozenset({"val", "test"})],
           "les trois": [frozenset({"train", "val", "test"})]}
    lignes = [[nom, nombre(sum(repartis[k] for k in cles))] for nom, cles in cas.items()]
    touches = sum(n for k, n in repartis.items() if len(k) > 1)
    if touches != corr["sujets_msd_dans_plusieurs_splits"]:
        raise ValueError("fuite interne : sujets.csv et le résumé JSON se contredisent")
    lignes.append([r"\textbf{total des sujets}", nombre(len(sujets))])
    tableau("fuite", "lr", ["Ensembles où tombent les cas d'un même sujet", "Sujets"], lignes,
            "Fuite interne au découpage de MSD Brain : un même patient sur plusieurs ensembles.",
            "data/splits/correspondance/sujets.csv")
    macro("fuiteSujets", nombre(len(sujets)))
    macro("fuiteInterne", nombre(touches))
    macro("fuitePlusieurs", nombre(corr["sujets_plusieurs_cas_msd"]))


def litterature() -> None:
    p = DOCS / "protocoles-experimentaux.md"
    nnu, swin = chercher(p, r"nnU-Net obtient un Dice moyen de ([\d,]+) % et Swin UNETR ([\d,]+) %")
    swin2, nnu2 = chercher(p, r"Dice moyen ET/WT/TC de ([\d,]+) pour Swin UNETR et de ([\d,]+) pour nnU-Net")
    (foie,) = chercher(p, r"la tumeur atteint un Dice de ([\d,]+) en CV 5 plis")
    (lecteurs,) = chercher(p, r"Dice médian de la tumeur hépatique entre lecteurs est de ([\d,]+) %")
    ens, seul = chercher(p, r"AURC×100 vaut ([\d,]+) contre ([\d,]+) pour un réseau seul")
    (voco,) = chercher(p, r"\+([\d,]+) % de DSC en moyenne sur 24 tâches")
    externe, sur, _ = chercher(p, r"(\d+) études sur (\d+) \((\d+) %\) ont une validation externe")

    def v(x: str) -> str:
        return x.replace(",", "{,}")
    pc = r"\,\%"
    lignes = [
        ["BraTS 2021, Dice moyen", f"nnU-Net {v(nnu)}{pc} ; Swin UNETR {v(swin)}{pc}",
         "Isensee et al., 2024 (arXiv:2404.09556), tableau 1", "P1, P3 : CV 5 plis, pas un split fixe"],
        ["BraTS 2021, Dice moyen", f"Swin UNETR {v(swin2)} ; nnU-Net {v(nnu2)}",
         "Hatamizadeh et al., 2022 (arXiv:2201.01266), tableau 2", "P1, P3 : CV 5 plis, sans écart-type"],
        ["MSD Liver, Dice tumeur", f"nnU-Net {v(foie)}", "Isensee et al., 2019 (arXiv:1904.08128), tableau F.6",
         "P4 : autres plis, aucun transfert"],
        ["LiTS, accord entre lecteurs", f"Dice médian {v(lecteurs)}{pc}",
         "Bilic et al. (arXiv:1901.04056), §4.3.1, 15 CT", "P4 : borne ce qu'un écart veut dire"],
        ["BraTS 2019, AURC $\\times$ 100", f"ensemble {v(ens)} ; réseau seul {v(seul)}",
         "Zenk et al., 2024 (arXiv:2406.03323)", "P2 : autre édition, autre décalage, 5 membres"],
        ["Préentraînement sur CT", f"+{v(voco)}{pc} de Dice en moyenne", "Wu et al., 2024 (arXiv:2410.09890)",
         "P4 : moyenne de 24 tâches, sans détail par cancer"],
        ["Nodules pulmonaires", f"{externe} études sur {sur} avec validation externe",
         "Gao et al., 2025 (Eur. Radiol.)", "P1, P2 : motive le test externe"],
    ]
    tableau("litterature", r"L{3.3cm}L{3.9cm}L{4.6cm}L{3.7cm}", ["Mesure", "Valeur publiée", "Article", "Usage, écart"],
            lignes, "Valeurs de la littérature, telles que les donne le document des protocoles. Aucune ne vient de ce "
            "projet et aucune n'est comparable au chiffre près.", "docs/protocoles-experimentaux.md, sections 1 et 4",
            r"\footnotesize")
    macro("testsPassent", chercher(p, r"\*\*(\d+) tests passent\*\*")[0])


def reglages(donnees: Path) -> None:
    fichiers = [DEPOT / "configs" / "brats_unet.yaml",
                *(donnees / "experiments" / run / "config.yaml" for run in ESSAIS)]
    noms = [("channels", "canaux par niveau"), ("patch", "taille du patch (voxels)"), ("epochs", "epochs"),
            ("batch_size", "volumes par pas"), ("samples_per_volume", "patchs par volume"), ("lr", "taux de départ"),
            ("val_every", "validation tous les (epochs)"), ("max_cases", "cas par ensemble")]
    lignes = []
    for cle, nom in noms:
        valeurs = ["tous" if v == "null" else v.replace(".", "{,}") for v in (reglage(f, cle) for f in fichiers)]
        lignes.append([nom, *valeurs])
    tableau("reglages", r"L{3.6cm}L{3.3cm}L{2.5cm}L{2.5cm}L{2.9cm}",
            ["Réglage", r"Prévu pour P1", "Essai T19d", "Essai L1", "Essai L4"], lignes,
            "Réglages prévus pour P1, face à ceux des trois essais de chaîne. Les essais sont bien plus petits : ils ne "
            "disent rien du modèle prévu.", "configs/brats_unet.yaml ; experiments/*/config.yaml (hors git)",
            r"\footnotesize")
    for nom, cle in (("pUnEpochs", "epochs"), ("pUnBoot", "n_boot")):
        macro(nom, nombre(int(reglage(fichiers[0], cle))))


def essais(donnees: Path) -> None:
    dossier = donnees / "experiments"
    presents = {p.name for p in dossier.iterdir() if p.is_dir()}  # nnU-Net écrit run.json, pas summary.json
    if presents != set(ESSAIS):
        raise ValueError(f"experiments/ contient {sorted(presents)} au lieu de {sorted(ESSAIS)} : le rapport dit "
                         "qu'aucun vrai entraînement n'existe, le mettre à jour avant de relancer")
    lignes = []
    for run, court in ESSAIS.items():
        s = lire_json(dossier / run / "summary.json")
        h = lire_csv(dossier / run / "history.csv")
        if len(h) != s["epochs_done"] or s["device"] != "cpu" or set(s["cases"].values()) != {4}:
            raise ValueError(f"{run} : ce n'est plus un essai de 4 cas sur CPU")
        dice = s["best_val_dice_mean"]
        pertes = [nombre(float(e["train_loss"]), 2) for e in h]
        lignes.append([tex(run), JEUX[s["dataset"]], nombre(len(h)), " puis ".join(pertes),
                       "non mesuré" if dice is None else nombre(dice, 4),
                       " puis ".join(nombre(float(e["seconds"])) for e in h)])
        macro(f"duree{court}", nombre(sum(float(e["seconds"]) for e in h)))
    macro("diceTdixNeuf", lignes[0][4])
    macro("diceLun", lignes[1][4])
    tableau("essais", r"llrL{2.6cm}rL{2.6cm}",
            ["Essai", "Jeu", "Epochs", "Perte", "Dice validation", "Durée par epoch (s)"], lignes,
            "Les trois essais de chaîne : 4 cas par ensemble, sur CPU, une graine. « Dice validation » : moyenne des "
            "trois classes annotées, pas des régions WT, TC et ET. \\textbf{Ces chiffres montrent que "
            "la chaîne tourne ; ils ne mesurent pas la qualité d'un modèle.}",
            "experiments/*/summary.json et history.csv (hors git)")

    vrai = {c["case_id"]: c["split"] for c in lire_csv(SPLITS / "brats2021.csv")}
    utilises = {c["case_id"] for run in ("essai-brats-l1", "essai-brats-l4")
                for c in lire_csv(dossier / run / "split.csv")}
    au_centre = sum(vrai[c] == "test_externe" for c in utilises)
    if au_centre != len(utilises):
        raise ValueError("les cas des essais BraTS ne sont plus tous au centre 18 : corriger le résumé et la section 8")
    macro("essaisCasBrats", nombre(len(utilises)))
    macro("essaisCasCentre", nombre(au_centre))

    evals = {s: dossier / "essai-brats-l4" / "eval" / s for s in ("test", "test_externe")}
    resumes = {}
    for s, d in evals.items():
        r = lire_json(d / "summary.json")
        if r["cases"] != 4:
            raise ValueError("évaluation de l'essai L4 : plus de 4 cas")
        resumes[s] = {(m["metrique"], m["region"], m["sous_groupe"]): m["valeur"] for m in r["summary"]}
        resumes[s]["volume"] = median(float(c["WT_pred_ml"]) for c in lire_csv(d / "per_case.csv"))
        resumes[s]["verite"] = median(float(c["WT_gt_ml"]) for c in lire_csv(d / "per_case.csv"))
    choix = [(("dice", "moyenne", "tous"), "Dice moyen des trois régions", 3),
             (("dice", "WT", "tous"), "Dice WT", 3), (("dice", "TC", "tous"), "Dice TC", 3),
             (("dice", "ET", "tous"), "Dice ET", 4), (("hd95_mm", "WT", "tous"), "HD95 WT (mm)", 0),
             (("sensibilite_lesion", "WT", "toutes"), "sensibilité par lésion, WT", 2),
             (("faux_positifs_par_cas", "WT", "tous"), "faux positifs par cas, WT", 0),
             ("verite", "volume WT de la vérité (mL, médiane)", 0),
             ("volume", "volume WT prédit (mL, médiane)", 0),
             (("ece", "boite_englobante", "tous"), "ECE", 2), (("brier", "boite_englobante", "tous"), "Brier", 2)]
    lignes = [[nom, *(nombre(resumes[s][cle], d) for s in evals)] for cle, nom, d in choix]
    tableau("evaluation", "lrr", ["Sortie de l'évaluation", "Dossier « test »", "Dossier « test externe »"], lignes,
            "Essai L4 : ce que la chaîne d'évaluation écrit pour un modèle presque non entraîné (2 epochs, 4 cas). "
            r"\textbf{Vérification de la chaîne, pas un résultat.} Les deux colonnes portent des noms de dossier : les "
            "8 cas viennent tous du centre 18.",
            "experiments/essai-brats-l4/eval/*/summary.json et per_case.csv (hors git)")
    macro("essaiDiceTest", lignes[0][1])
    macro("essaiFP", lignes[6][1])
    macro("essaiVolPredit", lignes[8][1])
    macro("essaiVolVrai", lignes[7][1])
    macro("essaiSensibilite", lignes[5][1])


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--donnees", type=Path, default=DEPOT, help="dossier des résultats hors git")
    donnees = args.parse_args().donnees.resolve()
    if not (donnees / "experiments").is_dir():
        raise SystemExit("experiments/ absent du dossier de données : donner --donnees")
    infos = decoupages()
    jeux(donnees, infos)
    lidc()
    fuite()
    litterature()
    reglages(donnees)
    essais(donnees)
    finir()


if __name__ == "__main__":
    main()
