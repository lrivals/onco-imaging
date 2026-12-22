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
