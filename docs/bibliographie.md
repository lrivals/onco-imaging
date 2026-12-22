# Bibliographie de départ

Liste de départ, à verser dans la base paperdb `oncologie` (axe entre crochets). Les liens sont ceux du cadrage
initial ; à vérifier à l'ingestion.

## Vues d'ensemble [surveys]

- Deep Learning for Medical Image-Based Cancer Diagnosis (2023) — https://www.mdpi.com/2072-6694/15/14/3608
- Multi-modal tumor segmentation methods based on deep learning: a narrative review (2024) — https://qims.amegroups.org/article/view/119996/html
- Convolutional neural networks for tumor segmentation by cancer type and imaging modality: a systematic review (2025) — https://link.springer.com/article/10.1007/s13721-025-00556-8
- A review of deep learning for brain tumor analysis in MRI (2024) — https://www.nature.com/articles/s41698-024-00789-2
- Deep learning based brain tumor segmentation: a survey (2023) — https://link.springer.com/article/10.1007/S40747-022-00815-5

## Segmentation [segmentation]

À lire dans cet ordre :

1. U-Net (2015) — arXiv 1505.04597
2. 3D U-Net (2016) — arXiv 1606.06650
3. nnU-Net (Nature Methods 2021) — https://www.nature.com/articles/s41592-020-01008-z (préprint arXiv 1809.10486)
4. UNETR (2022) — arXiv 2103.10504
5. Swin-Unet (2022) — arXiv 2105.05537
6. Swin UNETR, tumeurs cérébrales en IRM (2022) — arXiv 2201.01266

## Multimodalité [multimodal]

- Deep learning for brain tumor segmentation in multimodal MRI images: a review (2025) — https://www.sciencedirect.com/science/article/pii/S0262885625000514
- Application of deep learning-based multimodal fusion technology in cancer diagnosis: a survey (2025) — https://www.sciencedirect.com/science/article/pii/S0952197624021316
- Visual-language foundation models in medical imaging: systematic review and meta-analysis (2025) — https://www.sciencedirect.com/science/article/pii/S0169260725002871

Thèmes : early / intermediate / late fusion, cross-attention, encodeurs par modalité, modalités manquantes,
apprentissage contrastif.

## Ganglions, métastases, stadification [staging]

- Predicting lymph node metastasis in thyroid cancer: CT/MRI radiomics and deep learning, meta-analysis (2025) — https://pubmed.ncbi.nlm.nih.gov/39742800/
- Deep learning for malignant lymph node segmentation and detection: a review (2025) — https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2025.1526518/full
- Principes de stadification : https://www.cancer.gov/about-cancer/diagnosis-staging/staging ;
  https://www.facs.org/media/xuxfkbpb/principles_cancer_staging.pdf

Thèmes : radiomique et deep learning, invasion ganglionnaire, métastases, classification ordinale, survie.

## Modèles de fondation [foundation]

- Foundation Models in Medical Imaging – A Review and Outlook (2025) — arXiv 2506.09095
- TITAN, a multimodal whole-slide foundation model for pathology (Nature Medicine 2025) — https://www.nature.com/articles/s41591-025-03982-3
- Multi-Modal Foundation Models for Computational Pathology: A Survey (2025) — https://pmc.ncbi.nlm.nih.gov/articles/PMC13081565/
- Foundation models in computational pathology (BMJ Oncology 2026) — https://bmjoncology.bmj.com/content/5/1/e001102
- Foundation Models in Cancer Pathology (Research 2026) — https://spj.science.org/doi/10.34133/research.1332
- UNI — https://github.com/mahmoodlab/UNI ; Virchow — https://huggingface.co/paige-ai/Virchow

UNI, Virchow et TITAN ne traitent que la pathologie, pas l'IRM ni le scanner.

## Fiabilité et validation clinique [reliability]

- CONSORT-AI — https://www.nature.com/articles/s41591-020-0941-0
- DECIDE-AI — https://www.nature.com/articles/s41591-022-01772-9
- TRIPOD+AI — https://www.equator-network.org/reporting-guidelines/tripod-ai/

Thèmes : explicabilité, incertitude, dérive de jeu de données et adaptation de domaine, calibration, validation
externe, biais d'équipement et de population, fuites entre entraînement et test.

## Jeux de données [datasets]

BraTS, Medical Segmentation Decathlon, LIDC-IDRI, CAMELYON16, CPTAC/TCIA : articles de référence de chaque jeu à
ajouter (voir [cadrage.md](cadrage.md#jeux-de-données)).

## Dans la base (22/12/2026)

39 articles arXiv ingérés dans `oncologie` : les 7 de départ, 29 trouvés par citations et par recherche par axe,
et 3 versions arXiv d'articles de la liste (revue de segmentation des tumeurs cérébrales, nnU-Net, revue des modèles
de fondation multimodaux en pathologie). Liste : `INDEX.md` de la base.

## À télécharger à la main

paperdb ne télécharge que sur arXiv. Pour chacun : PDF + export `.ris` de l'éditeur, de même nom, dans
`~/Documents/Perso/PaperDatabase/bases/oncologie/inbox/`, puis `paperdb --base oncologie ingest`.
« libre » : accès ouvert selon OpenAlex ; « abonnement » : il faut un accès.

| # | Titre | Année | DOI | Accès |
|---|---|---|---|---|
| 1 | Deep Learning for Medical Image-Based Cancer Diagnosis | 2023 | 10.3390/cancers15143608 | libre |
| 2 | Multi-modal tumor segmentation methods based on deep learning: a narrative review | 2024 | 10.21037/qims-23-818 | libre |
| 3 | Convolutional neural networks for tumor segmentation by cancer type and imaging modality: a systematic review | 2025 | 10.1007/s13721-025-00556-8 | libre |
| 4 | A review of deep learning for brain tumor analysis in MRI | 2025 | 10.1038/s41698-024-00789-2 | libre |
| 5 | A Review of Explainable Deep Learning Cancer Detection Models in Medical Imaging | 2021 | 10.3390/app11104573 | libre |
| 6 | Deep learning for brain tumor segmentation in multimodal MRI images: A review of methods and advances | 2025 | 10.1016/j.imavis.2025.105463 | abonnement |
| 7 | Application of deep learning-based multimodal fusion technology in cancer diagnosis: A survey | 2025 | 10.1016/j.engappai.2024.109972 | abonnement |
| 8 | Visual-language foundation models in medical imaging: A systematic review and meta-analysis of diagnostic and analytical applications | 2025 | 10.1016/j.cmpb.2025.108870 | abonnement |
| 9 | Multimodal deep learning for biomedical data fusion: a review | 2022 | 10.1093/bib/bbab569 | libre |
| 10 | Predicting lymph node metastasis in thyroid cancer: systematic review and meta-analysis on the CT/MRI-based radiomics and deep learning models | 2024 | 10.1016/j.clinimag.2024.110392 | abonnement |
| 11 | Deep learning for malignant lymph node segmentation and detection: a review | 2025 | 10.3389/fimmu.2025.1526518 | libre |
| 12 | Preoperative Prediction of Lymph Node Metastasis in Colorectal Cancer with Deep Learning | 2022 | 10.34133/2022/9860179 | libre |
| 13 | Predicting gastric cancer outcome from resected lymph node histopathology images using deep learning | 2021 | 10.1038/s41467-021-21674-7 | libre |
| 14 | Deep learning radiomic nomogram can predict the number of lymph node metastasis in locally advanced gastric cancer: an international multicenter study | 2020 | 10.1016/j.annonc.2020.04.003 | libre |
| 15 | Enhanced Lung Cancer Detection and TNM Staging Using YOLOv8 and TNMClassifier: An Integrated Deep Learning Approach for CT Imaging | 2024 | 10.1109/access.2024.3462629 | libre |
| 16 | Deep learning model shows pathologist-level detection of sentinel node metastasis of melanoma and intra-nodal nevi on whole slide images | 2024 | 10.3389/fmed.2024.1418013 | libre |
| 17 | Identification of nodal micrometastasis in colorectal cancer using deep learning on annotation-free whole-slide images | 2021 | 10.1038/s41379-021-00838-2 | libre |
| 18 | Foundation models in computational pathology: methods, applications and clinical implications | 2026 | 10.1136/bmjonc-2026-001102 | libre |
| 19 | Foundation Models in Cancer Pathology: Techniques, Applications, and Future Directions | 2026 | 10.34133/research.1332 | libre |
| 20 | Reporting guidelines for clinical trial reports for interventions involving artificial intelligence: the CONSORT-AI extension | 2020 | 10.1038/s41591-020-1034-x | libre |
| 21 | Reporting guideline for the early-stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI | 2022 | 10.1038/s41591-022-01772-9 | libre |
| 22 | TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods | 2024 | 10.1136/bmj-2023-078378 | libre |
| 23 | Uncertainty Quantification in Medical Image Segmentation: A Comprehensive Survey | 2026 | 10.3390/jimaging12080341 | libre |
| 24 | Deep learning in pulmonary nodule detection and segmentation: a systematic review | 2024 | 10.1007/s00330-024-10907-0 | libre |
| 25 | On the performance of lung nodule detection, segmentation and classification | 2021 | 10.1016/j.compmedimag.2021.101886 | abonnement |
| 26 | The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS) | 2014 | 10.1109/tmi.2014.2377694 | libre |
| 27 | The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A Completed Reference Database of Lung Nodules on CT Scans | 2011 | 10.1118/1.3528204 | libre |
| 28 | Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer (CAMELYON16) | 2017 | 10.1001/jama.2017.14585 | libre |
| 29 | A machine learning approach to radiogenomics of breast cancer: a study of 922 subjects and 529 DCE-MRI features (Duke-Breast-Cancer-MRI) | 2018 | 10.1038/s41416-018-0185-8 | libre |

Le lien CONSORT-AI du cadrage initial (s41591-020-0941-0) ne mène à aucun article : le DOI ci-dessus est le bon.
