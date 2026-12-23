# Données : licences, accès et pièges

Relevé fait le 22/12/2026 sur les pages officielles (liens ci-dessous) avant tout téléchargement (T10).
Les conditions changent : relire la page d'un jeu avant de le télécharger à nouveau ou de publier.

Règles communes au projet :

- rien de ces données dans git (dépôt public) ; seuls les identifiants de cas publics des splits
  (`data/splits/`) et des statistiques agrégées (`docs/stats/`) y sont ;
- le dossier Drive `MyDrive/OncoImaging/` reste privé : copie de travail, pas une redistribution ;
- ne jamais chercher à réidentifier un patient (règle TCIA, valable pour tous les jeux) ;
- citer chaque jeu utilisé (DOI et article de référence) dans tout rapport ou publication.

## Vue d'ensemble

| Jeu | Licence | Accès | Taille | Statut au 22/12/2026 |
|---|---|---|---|---|
| MSD Task01 BrainTumour | CC BY-SA 4.0 | libre, sans compte (miroir AWS) | 7,6 Go | split fixé ; téléchargement en file de calcul |
| MSD Task03 Liver | CC BY-SA 4.0 | libre, sans compte (miroir AWS) | 28,9 Go | split fixé ; téléchargement en file de calcul |
| LIDC-IDRI | CC BY 3.0 | libre, sans compte (API TCIA) | 128 Go (CT seuls) | split fixé ; 2 séries sur 1 018 ; reste en file |
| BraTS 2021 | Synapse (voie retenue) : non commercial, remerciement et citations imposés ; TCIA : CC BY 4.0 | Synapse : compte + accord ; TCIA : libre, client IBM Aspera | ~13 Go (segmentation, Synapse) ; 142 Go (TCIA, deux tâches) | téléchargé le 22/12 (copie BraTS 2023 GLI, accord accepté), 1 251 cas vérifiés |
| CAMELYON16 | CC0 1.0 | libre, sans compte (AWS) | ~900 Go | phase 4 (T45), rien de téléchargé |
| CPTAC (ex. CPTAC-LUAD) | CC BY 4.0 (v13, images) | libre (TCIA) ; clinique sur PDC/GDC | LUAD : 45 Go radiologie, 431 Go lames | phase 4 (T40), rien de téléchargé |
| Duke-Breast-Cancer-MRI | **CC BY-NC 4.0** | libre (TCIA) | 369 Go | priorité basse, rien de téléchargé |

## Medical Segmentation Decathlon (MSD)

- Source : [registry.opendata.aws/msd](https://registry.opendata.aws/msd/) (seau `msd-for-monai`, région
  us-west-2, « No AWS account required ») ; site [medicaldecathlon.com](http://medicaldecathlon.com).
- Licence : CC BY-SA 4.0 International selon la page AWS (qui renvoie vers le texte CC BY 4.0) : à
  défaut de précision, appliquer la plus stricte, **BY-SA** : citer, et partager toute donnée dérivée
  redistribuée sous la même licence. Nous ne redistribuons rien.
- Citation : Simpson et al., « A large annotated medical image dataset for the development and
  evaluation of segmentation algorithms », [arXiv:1902.09063](https://arxiv.org/abs/1902.09063) ;
  « Medical Segmentation Decathlon was accessed on 2026-12-22 from https://registry.opendata.aws/msd ».
- Téléchargement : `tools/get_datasets.sh download msd_brain msd_liver` (tar, MD5 de MONAI vérifié,
  fichiers AppleDouble `._*` exclus, nombre de cas contrôlé contre `dataset.json`).
- Task01 BrainTumour : 484 cas annotés + 266 sans label (`imagesTs`), IRM 4 canaux dans un NIfTI 4D
  (FLAIR, T1w, T1gd, T2w) ; labels 1 œdème, 2 tumeur non rehaussée, 3 tumeur rehaussée.
  **Piège : ce ne sont pas les labels de BraTS** (BraTS 2021 : 1 nécrose, 2 œdème, 4 rehaussement ;
  copie BraTS 2023 utilisée ici : 1 nécrose, 2 œdème, 3 rehaussement) ;
  les régions WT/TC/ET se reconstruisent différemment (configs/data.yaml).
  **Piège : ces cas viennent de BraTS 2016-2017**, donc ils sont aussi dans BraTS 2021. Ne pas
  entraîner sur l'un et tester sur l'autre ; pour combiner les deux, il faudra une table de
  correspondance des sujets (BraTS publie un fichier de correspondance avec TCIA,
  `BraTS2021_MappingToTCIA.xlsx`, mais pas avec MSD : à établir, par exemple par comparaison des
  volumes) et `splits.check_disjoint`.
- Task03 Liver : 131 cas annotés + 70 sans label, CT ; labels 1 foie, 2 tumeur. Cas issus de LiTS.
- Un cas MSD est traité comme un patient (pas d'identifiant patient publié).

## LIDC-IDRI

- Source : [TCIA, collection LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/),
  DOI [10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX).
- Licence : CC BY 3.0 (images, annotations XML, tableaux) ; règles d'usage TCIA
  ([Data Usage Policies](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/)).
- Accès : libre. La page indique le TCIA Data Retriever ; l'API REST publique (NBIA v1, `getSeries`,
  `getImage`) répond sans compte et sert le même contenu : `scripts/download_lidc.py`.
- Citation : Armato III et al. (2015), « Data From LIDC-IDRI » (DOI ci-dessus), l'article de
  référence (Armato et al., Med. Phys. 2011) et remerciements au NCI et à la FNIH.
- Contenu : 1 010 patients ; 1 018 séries CT (les radiographies DX/CR de la collection ne sont pas
  téléchargées) ; 128 Go. **8 patients ont deux scanners** (LIDC-IDRI-0132, 0151, 0315, 0332, 0355,
  0365, 0442, 0484) : le découpage par patient les garde ensemble.
- Annotations : jusqu'à 4 radiologues par scanner, contours des nodules de 3 mm ou plus, en lecture
  non consensuelle. Nous utilisons la base embarquée par [pylidc](https://pylidc.github.io/)
  (6 859 annotations) : regroupement des annotations par nodule, masque de consensus à 50 % des
  lecteurs. `LIDC-XML-only.zip` et le tableau des nodules sont gardés dans `data/raw/lidc/meta/`.
  **Pièges** : la page TCIA liste des erreurs connues dans les XML ; 14 groupes pylidc ont plus de
  4 annotations (nodules voisins fusionnés) ; un nodule tracé par un seul lecteur n'est pas un
  consensus : la sensibilité se mesurera par niveau d'accord (≥ 1, ≥ 3 lecteurs).
- pylidc 0.2.3 utilise des alias numpy retirés : `onco.data.lidc.load_pylidc` les lui fournit sans
  toucher au numpy global.

## BraTS 2021 (téléchargé le 22/12, copie BraTS 2023 GLI)

Deux voies, mêmes images de segmentation :

1. **Synapse** ([syn25829067](https://www.synapse.org/#!Synapse:syn25829067)) : compte Synapse
   gratuit, puis acceptation des conditions du projet ; les conditions actuelles (copie BraTS 2023
   Adult Glioma, syn51156910) annoncent une licence **CC BY-NC** et une phrase de remerciement
   imposée. Données d'entraînement de la segmentation : 1 251 cas, ~13 Go. Téléchargement
   automatisable par `synapseclient` avec un jeton personnel rangé hors du dépôt
   (`~/.synapseConfig`).
2. **TCIA** ([RSNA-ASNR-MICCAI-BraTS-2021](https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/),
   DOI 10.7937/jc8x-9874) : **CC BY 4.0**, sans inscription, mais le paquet (142 Go, segmentation et
   classification) passe par IBM Aspera (faspex) : client à installer, téléchargement lancé depuis le
   navigateur. Les DICOM sources de TCGA, IvyGAP, CPTAC et ACRIN y sont en accès contrôlé (non requis).

Voie retenue le 22/12/2026 : **Synapse** (11 fois moins lourd, format du challenge, téléchargement
scriptable une fois le jeton créé).

Conditions publiées sur la page « Rules & Resources » du projet Synapse BraTS 2021 (wiki lu le
22/12/2026 par l'API publique de Synapse, sans compte) :

- respecter les conditions d'utilisation de Synapse (Synapse Governance) et le règlement des
  challenges DREAM ;
- **remerciement imposé**, mot pour mot : « Data used in this publication were obtained as part of
  the RSNA-ASNR-MICCAI Brain Tumor Segmentation (BraTS) Challenge project through Synapse ID
  (syn25829070). » ;
- **citations imposées** dans toute recherche qui utilise les données : Baid et al. 2021
  ([arXiv:2107.02314](https://arxiv.org/abs/2107.02314)) ; Menze et al., IEEE TMI 34(10), 2015
  (DOI 10.1109/TMI.2014.2377694) ; Bakas et al., Sci. Data 4:170117, 2017
  (DOI 10.1038/sdata.2017.117) ; et, si la revue accepte les citations de données, Bakas et al.,
  TCIA 2017, TCGA-GBM (DOI 10.7937/K9/TCIA.2017.KLXWJJ1Q) et TCGA-LGG (DOI 10.7937/K9/TCIA.2017.GJQ7R0EF) ;
- usage **non commercial** (la page précise que les résultats publiés sur MLPerf.org le restent) ;
- données externes : permises pour une publication scientifique, à condition de le dire et de
  donner aussi les résultats obtenus avec BraTS 2021 seul.

### Accès aux données sur Synapse (lu le 22/12/2026 avec un compte)

**Mise à jour du 22/12 : la page BraTS 2021 est archivée et ses données ne se téléchargent plus**,
même pour un membre de l'équipe ci-dessous (vérifié). La cohorte est reprise dans **BraTS 2023 –
Adult Glioma** (syn51156910) : accord du dossier de données à accepter, licence **CC BY-NC 4.0**,
phrase de remerciement propre à BraTS 2023, partage du nom d'utilisateur Synapse avec les
organisateurs. Textes complets : [brats2021-synapse.md](brats2021-synapse.md). La suite de cette
section décrit la voie 2021, gardée pour mémoire.

Le dossier de données (syn25829070) n'est lisible que par les membres de l'équipe **« BraTS 2021
Participants Staging »** (équipe 3427584, adhésion libre). Pour la rejoindre, il faut accepter deux
accords, sans certification Synapse ni profil validé. Aucun des deux ne nomme de licence (CC BY-NC
ou autre) : les conditions sont celles de la page « Rules & Resources » ci-dessus, plus ces accords.

Accord 9605389, texte affiché :

> Please read the full [DREAM Challenge Rules](https://www.synapse.org/#!Synapse:syn10144147/wiki/448310).
> These rules cover: who can participate; what you need to submit to be evaluated as a best
> performer; how to participate as an individual and on teams; your right to participate
> anonymously; that DREAM Challenges are IP-free and open source; how we will resolve disagreements
> with participants. (To participate anonymously, you must update your Synapse username to a
> pseudonym.) By clicking "Accept" you confirm that you have read and accept the DREAM Challenge
> Rules.

Accord 9605390, texte affiché :

> **Access to the BraTS Challenge data requires agreement to the following terms:**
>
> - **Embargo:** Challenge participants agree not to report overall Challenge results or any
>   analysis related to the overall results in this Challenge until the organizers and Challenge
>   participants have jointly published an overview paper on the results from the
>   RSNA-ASNR-MICCAI Brain Tumor Segmentation (BraTS) Challenge and the best performing strategies
>   used in the Challenge. Challenge participants are encouraged to submit their results and
>   description of their methods for publication in the official Challenge Springer LNCS
>   proceedings. This submission is due prior to the conclusion of the Challenge.
> - **Acknowledgement and Citation:** Challenge participants are permitted to use, publish and
>   present the Challenge results, after the embargo period, provided they cite the associated
>   references provided in the [Challenge Data full Conditions for Use](https://www.synapse.org/#!Synapse:syn25829067/wiki/610865).
> - **Data Use:** Participants are NOT allowed to use additional public and/or private data (from
>   their own institutions) as a supplement to the provided BraTS data, for the training of the
>   algorithm chosen to be ranked. Similarly, using models that were pretrained on such datasets is
>   NOT allowed.

Effet pour ce projet : la clause « Data Use » vise l'algorithme soumis au classement du défi ; le
projet ne soumet rien au classement. L'embargo porte sur les résultats d'ensemble du défi.

Téléchargement, une fois l'accord BraTS 2023 accepté : `tools/get_datasets.sh download brats2021`.
Le script `scripts/download_brats.py` cherche dans le dossier de données BraTS 2023 (`--list` affiche
son contenu) l'archive d'entraînement GLI et la table de correspondance avec BraTS 2017, les
télécharge avec contrôle MD5, puis chaque cas est vérifié (4 modalités et la segmentation,
1 251 cas) avant le témoin `raw/brats2021/.complete`. Le jeton
reste dans `~/.synapseConfig` (ou `SYNAPSE_AUTH_TOKEN`), jamais dans le dépôt. Une archive déjà
téléchargée à la main se donne par `BRATS_ARCHIVE=<chemin>` ou se dépose dans `data/downloads/`.

Contenu vérifié le 23/12 (archive et table téléchargées par Léonard, MD5 conformes à Synapse) :

- Rangement : `data/raw/brats2021/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/BraTS-GLI-xxxxx-000/`,
  1 251 dossiers, chacun avec `BraTS-GLI-xxxxx-000-{t1n,t1c,t2w,t2f,seg}.nii.gz` (T1 natif, T1 injecté,
  T2, FLAIR, segmentation). La table `BraTS2023_2017_GLI_Mapping.xlsx` est copiée à côté.
- Géométrie et labels lus avec nibabel sur 3 segmentations (BraTS-GLI-00000, 00740, 01666) :
  240 × 240 × 155, voxels de 1 mm, stockées en float32 ; valeurs 0, 1, 2, 3 (**1 nécrose, 2 œdème,
  3 tumeur rehaussée : le label 4 de BraTS 2021 est renuméroté 3**). Le cas 01666 n'a pas de label 3.
- Table de correspondance, une feuille, 1 255 lignes, colonnes `BraTS2023`, `BraTS2021`, `BraTS2020`,
  `BraTS2019`, `BraTS2018`, `BraTS2017`, `Cohort Name (if publicly available)`,
  `Site No (represents the originating institution)`, `Local ID ` (espace final dans le nom).
  `BraTS2023` et `BraTS2021` sont remplies pour les 1 251 cas ; `BraTS2017` pour 285 (par exemple
  `Brats17_TCIA_231_1`), `BraTS2020` pour 369. Les 4 lignes en plus sont des cas IvyGAP de BraTS 2020
  absents de 2021. Cohortes : Private Collection 987, TCGA-GBM 102, TCGA-LGG 65, IvyGAP 34,
  CPTAC-GBM 33, priorToBraTS2017 30, ACRIN-FMISO-Brain 4. La colonne `BraTS2017` aide la
  correspondance avec MSD Brain (T19g), qui reprend les cas 2016-2017 sans leurs identifiants : faite le 23/12,
  voir [correspondance-msd-brats.md](correspondance-msd-brats.md).

## CAMELYON16 (phase 4)

- [registry.opendata.aws/camelyon](https://registry.opendata.aws/camelyon/) (seau `camelyon-dataset`,
  sans compte) ; licence **CC0** ; 399 lames entières, ~900 Go pour CAMELYON16 seul.
- Citation : Litjens et al., GigaScience 2018 (« 1399 H&E-stained sentinel lymph node sections… »).
- Volume incompatible avec le Drive et lourd pour le disque : à n'envisager que par sous-ensemble
  ou en patchs précalculés (décision en phase 4).

## CPTAC (phase 4)

- Collections TCIA par cancer (ex. [CPTAC-LUAD](https://www.cancerimagingarchive.net/collection/cptac-luad/),
  DOI 10.7937/K9/TCIA.2018.PAT12TBS) : images radiologiques et lames, **CC BY 4.0** pour LUAD v13.
- Données cliniques et moléculaires : hors TCIA, sur le Proteomic Data Commons (PDC) et le Genomic Data
  Commons (GDC) ; certaines données génomiques sont en accès contrôlé (dbGaP), non requises ici.
- Peu de patients ont de la radiologie (CPTAC-LUAD : 38 sur 244) : l'audit T40 dira si la
  stadification multimodale est faisable.
- Depuis le 8 juillet 2025, TCIA n'héberge plus de collection à accès contrôlé : les demandes passent
  par dbGaP.

## Duke-Breast-Cancer-MRI (priorité basse)

- [TCIA](https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/), DOI
  10.7937/TCIA.e3sv-re93 ; **CC BY-NC 4.0** (usage non commercial) ; 922 patients, 369 Go ; boîtes des
  lésions, segmentations du sein et du tissu fibroglandulaire, tableau clinique.

## Ce qui demande une inscription ou un accord

| Jeu | Ce qu'il faut | Qui |
|---|---|---|
| BraTS 2021 (Synapse, voie retenue) | compte Synapse, jeton personnel dans `~/.synapseConfig`, équipe « BraTS 2021 Participants Staging », accord du dossier de données BraTS 2023 (CC BY-NC) : faits le 22/12 | Léonard (T11, fait) |
| BraTS 2021 (TCIA, voie écartée) | client IBM Aspera, téléchargement depuis le navigateur | — |
| CPTAC, données génomiques contrôlées | demande dbGaP | non requis |
| MSD, LIDC-IDRI, CAMELYON16, CPTAC images, Duke | rien (accès libre) | — |
