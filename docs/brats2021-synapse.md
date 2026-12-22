# BraTS 2021 sur Synapse : textes de référence

Textes recopiés tels qu'affichés sur Synapse le 22/12/2026 (fautes d'origine comprises). Résumé des
conditions et effet pour le projet : [donnees.md](donnees.md#brats-2021-accès-en-cours-t11).

## À retenir

- **La page du défi BraTS 2021 est archivée : ses données ne se téléchargent plus là.** Vérifié le
  22/12 : même membre de l'équipe « BraTS 2021 Participants Staging », le compte reçoit « accès
  refusé » sur le dossier syn25829070. BraTS 2021 est repris dans **BraTS 2023 – Adult Glioma**
  (projet syn51156910), dont le dossier de données demande son propre accord (ci-dessous) : c'est la
  voie de téléchargement retenue.
- Le règlement DREAM (ci-dessous) s'accepte en rejoignant une équipe de participants. Points qui
  touchent le projet : un manuscrit qui utilise les données se partage avec les organisateurs, qui
  vérifient sous 2 semaines qu'il ne rapporte pas les résultats d'ensemble du défi (restriction levée
  une fois la publication du défi parue) ; arbitrage obligatoire en cas de litige.

## Accord du dossier de données BraTS 2023 (accord Synapse 9606684)

Porte sur le dossier « Data » (syn64952532) du projet BraTS 2023, accès en téléchargement.
**Accepté par Léonard le 22/12/2026** (Synapse affiche « You have accepted the terms of use » ;
statut vérifié par l'API, téléchargement autorisé). Texte affiché :

> To use the BraTS 2023 Data (“Data”) you must agree to the following Terms and Conditions.
>
> - **CC-BY-NC License Restriction**: The Data is subject to a CC-BY-NC license.
>   – You agree to include proper citations as delineated on the [Data Access/Downloads page](https://www.synapse.org/Synapse:syn51156910/wiki/627000), including the attribution statement below.
>   – Data can be used for non-commercial use only. See https://creativecommons.org/licenses/by-nc/4.0/
> - **Attribution Statement**: Research publications must acknowledge the BraTS challenge organizing
>   members as follows: "Data used in this publication were obtained as part of the Brain Tumor
>   Segmentation (BraTS) Challenge project through Synapse ID: [syn51156910](https://www.synapse.org/Synapse:syn51156910/wiki/)."
> - **User Information**: By accepting these terms and downloading the Data, you consent to Sage
>   Bionetworks sharing your download activity and user information with the Challenge organizers
>   to evaluate use of the Data, if requested for purposes related to the Data. Your permission
>   allows Sage Bionetworks to disclose your Synapse username and any information you provide in
>   your user profile. Challenge organizers may use your Synapse username to contact you for
>   purposes related to the Data. See the [Sage Bionetworks Privacy Policy](https://www.synapse.org/TrustCenter:PrivacyPolicy)
>   for more information about privacy on the Synapse platform.
> - **Data Usage Agreement / Citations**: You are free to use and/or refer to the BraTS 2023 datasets
>   in your own research, provided that you always cite the flagship manuscript (published or
>   pre-published) resulting from the Challenge, as well as the Challenge-specific manuscripts
>   outlined on the [Data Access/Downloads page](https://www.synapse.org/Synapse:syn51156910/wiki/627000)

Fichiers utiles du dossier BraTS-GLI (syn51514105) : `ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`
(syn51514132, les 1 251 cas d'entraînement de BraTS 2021) et `BraTS2023_2017_GLI_Mapping.xlsx`
(syn51615438, correspondance avec les sujets de BraTS 2017, donc avec MSD Brain : T19g).

### Citations exigées pour BraTS-GLI

D'après la page « Data Access/Downloads » (<https://www.synapse.org/Synapse:syn51156910/wiki/627000>,
lue le 22/12/2026). Toujours citer l'article de référence du défi, plus, pour BraTS-GLI :

1. U. Baid et al., « The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and
   Radiogenomic Classification », arXiv:2107.02314, 2021.
2. B. H. Menze et al., « The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS) », IEEE
   Transactions on Medical Imaging 34(10), 1993-2024 (2015), DOI 10.1109/TMI.2014.2377694.
3. S. Bakas et al., « Advancing The Cancer Genome Atlas glioma MRI collections with expert
   segmentation labels and radiomic features », Nature Scientific Data 4:170117 (2017),
   DOI 10.1038/sdata.2017.117.
4. Si la revue accepte les citations de données : S. Bakas et al., « Segmentation Labels and
   Radiomic Features for the Pre-operative Scans of the TCGA-GBM collection », TCIA, 2017,
   DOI 10.7937/K9/TCIA.2017.KLXWJJ1Q ; et « … of the TCGA-LGG collection », TCIA, 2017,
   DOI 10.7937/K9/TCIA.2017.GJQ7R0EF.
5. Pour tout jeu ou client MedPerf : A. Karargyris et al., « Federated benchmarking of medical
   artificial intelligence with MedPerf », Nature Machine Intelligence 5:799–810 (2023),
   DOI 10.1038/s42256-023-00652-2.

La page précise aussi que publier des résultats sur MLPerf.org compte comme un usage non commercial.

## Règlement des défis DREAM (résumé officiel)

Source : <https://www.synapse.org/#!Synapse:syn10144149/wiki/448311> ; règlement complet :
<https://www.synapse.org/#!Synapse:syn10144147/wiki/448310>.

> The DREAM Challenges mission is to encourage researchers to collaborate and share their ideas and
> innovations. The “DREAM Challenge Official Rules” (the “Official Rules”) are the terms and
> conditions that govern DREAM Challenges. By participating in a DREAM Challenge, you agree to and
> are bound by the Official Rules and the DREAM Principles. Below we have highlighted DREAM Challenge
> requirements and provisions. Keep in mind that this is only a summary. The Official Rules is the
> official document that govern DREAM Challenges.
>
> - You may only register once for a particular DREAM Challenge.
> - After you register individually, you may work alone or on one Team with other Challenge
>   Participants on a DREAM Challenge. All Teams must designate a Team Captain, and each Team member
>   must be a registered participant in the Challenge. It is up to each Team to organize its
>   submissions and to follow the Challenge submission requirements.
> - Before using external data, participants should consult the Challenge Description website for
>   any limitations and any additional Data Access Terms of Use affiliated with the Challenge to
>   verify that their use of a particular external data set is permitted.
> - All Entries must be formatted as specified on the particular Challenge Description website on
>   Synapse and must be submitted during the Challenge Period. Final Entries must always include a
>   written, publication-quality description of the submission with sufficiently clear information
>   to allow reproducibility.
> - Entries will be evaluated using scoring metrics specific to each Challenge.
> - DREAM/Sage make no claim to ownership of Entries or any intellectual property that they may
>   contain. However, you grant DREAM/Sage the right to make public and publish your qualified Entry.
> - Entries may not include any proprietary content such as proprietary software or databases
>   (including software/resources that require usage licenses and agreements). When submitting
>   source code, you should provide it to DREAM/Sage under an open source license that permits
>   DREAM/Sage to distribute the code to the public for research and development use. If you do not
>   provide information on licensing, submitted code shall be deemed submitted under the FreeBSD
>   license (http://www.linfo.org/bsdlicense.html).
> - DREAM/Sage makes no representations or warranties as to confidentiality.
> - Play by the rules. Prize awards are subject to verification of eligibility and compliance.
>   Suspected cheaters or those acting against the spirit of the Challenge will be disqualified.
> - When applicable, publication authorship byline(s) will be awarded to the top-performing
>   Challenge Team(s) in good standing. Challenge organizers reserve the right to organize the
>   publication authorship and contribution list in their sole discretion.
> - You are free to publish the results of your Challenge method and your Team ranking at any time.
>   However, participants agree to share the manuscript with the Challenge organizers who will
>   review it within 2 weeks and verify that it doesn’t report overall challenge results or any
>   analysis of the overall results as these are parts of the main Challenge Publication. These
>   restrictions are lifted once the Challenge Publication is online or in print.
> - By participating you are making representations to your Entry’s accuracy, propriety,
>   noninfringement, and legal compliance, and you are agreeing to indemnify DREAM/Sage and various
>   other parties from liability arising out of your participation in Challenges.
> - You are agreeing to a dispute resolution process and binding arbitration for any disputes,
>   waiving rights to pursue damages via court.
> - All decisions of DREAM/Sage and the Challenge Organizers, including as to eligibility, judging
>   and attribution, will be final and binding on all matters relating to a Challenge.

## Page d'accueil du défi BraTS 2021

Source : <https://www.synapse.org/#!Synapse:syn25829067>.

> 📢 **BraTS 2021 is now part of BraTS 2023 - Adult Glioma!**
> This challenge site is now archived. Data is no longer available for download here.

### Overview

Glioblastoma, and diffuse astrocytic glioma with molecular features of glioblastoma (WHO Grade 4
astrocytoma), are the most common and aggressive malignant primary tumor of the central nervous
system in adults, with extreme intrinsic heterogeneity in appearance, shape, and histology.
Glioblastoma patients have very poor prognosis, and the current standard of care treatment comprises
surgery, followed by radiotherapy and chemotherapy. The International Brain Tumor Segmentation
(BraTS) Challenges —which have been running since 2012— assess state-of-the-art machine learning (ML)
methods used for brain tumor image analysis in mpMRI scans.

### RSNA-ASNR-MICCAI BraTS Challenge 2021

The Brain Tumor Segmentation (BraTS) Challenge celebrates its 10th anniversary, and this year is
jointly organized by the Radiological Society of North America (RSNA), the American Society of
Neuroradiology (ASNR), and the Medical Image Computing and Computer Assisted Interventions (MICCAI)
society.

The RSNA-ASNR-MICCAI BraTS 2021 challenge utilizes multi-institutional multi-parametric magnetic
resonance imaging (mpMRI) scans, and focuses on (Task 1) the evaluation of state-of-the-art methods
for the segmentation of intrinsically heterogeneous brain glioblastoma sub-regions in mpMRI scans.
Furthermore, this year's challenge also focuses on (Task 2) the evaluation of classification methods
to predict the MGMT promoter methylation status at pre-operative baseline scans. Participants are
free to choose whether they want to focus only on one or both tasks.

NOTE: Task 2 is being hosted by Kaggle. Participants interested in submitting to this task should
visit this page.

### Challenge Question (Task 1 - Segmentation)

Task 1 of the BraTS Challenge is as follows:

**Brain Tumor Segmentation in mpMRI Scans.** The participants are called to address this task by
using the provided clinically-acquired training data to develop their method and produce
segmentation labels of the different glioma sub-regions.

The participants are called to upload their method in a containerized way for evaluation (See
Submission Tutorial (Docker)).

### Challenge Data

The RSNA-ASNR-MICCAI BraTS 2021 Challenge makes publicly available the largest and most diverse
retrospective cohort of glioma patients. Ample manually-annotated multi-institutional routine
clinically-acquired mpMRI scans of glioma are used as the training, validation, and testing data for
this year’s BraTS challenge.

Specifically, the datasets used in this year's challenge have been updated, since BraTS'20, with many
more routine clinically-acquired mpMRI scans from institutions that have not previously contributed
to BraTS, increasing the demographic diversity of the represented patient population. Ground truth
annotations of the tumor sub-regions are created and approved by expert neuroradiologists for every
subject included in the training, validation, and testing datasets to quantitatively evaluate the
predicted tumor segmentations of Task 1.

### Timeline (2021)

| Date | Étape |
|---|---|
| 1 Jul | (Pre)-Registration opens for Task 1. |
| 7 Jul | Training phase start (Release of training data + associated ground truth). |
| 2 Aug | Validation phase starts (Release of validation data. Hidden ground truth). |
| 22 Aug | Validation phases ends, submission queue closes. |
| 23 Aug at 10am EST | Final submission of short papers, reporting method & preliminary results. Participants must submit short paper to continue in Challenge. |
| 3 Sept | Contacting methods top-ranked in validation phase, to prepare slides for oral presentation at MICCAI. |
| 8 Sept | Final Docker submission phase opens. |
| 24 Sept | Final Docker submission phase closes. |
| 24 Sept - 15 Oct | Final ranking phase on unseen testing data. |
| 4 Oct | Challenge at MICCAI 2021. Presentations on validation phase results. |
| 15 Oct | Final model submission for Task 2 hosted on Kaggle. |
| 29 Nov | Challenge conlusion at RSNA 2021. Announcement of top 3 ranked teams & distribution of awards. |
| 12 Dec | Extended Camera-Ready LNCS paper submission deadline. |

(All deadlines are for 23:59 Eastern Time unless otherwise mentioned)

### How to Participate

Learn more about How to Participate to start competing.

### Data Contributors

- Christos Davatzikos, Ph.D. & Spyridon Bakas, Ph.D., Center ofr Biomedical Image Computing and Analytics, University of Pennsylvania, Philadelphia, PA, USA
- John Mongan, M.D., Ph.D. & Evan Calabrese, M.D., Ph.D. & Jeffrey D. Rudie, M.D., Ph.D. & Christopher Hess, M.D., Ph.D. & Soonmee Cha, M.D. & Javier Villanueva-Meyer, M.D., University of California San Francisco, CA, USA
- John B. Freymann & Justin S. Kirby - on behalf of The Cancer Imaging Archive (TCIA), Cancer Imaging Program, NCI, National Institutes of Health (NIH), USA
- Benedikt Wiestler, M.D., & Bjoern Menze, Ph.D., Technical University of Munich, Germany
- Bjoern Menze, Ph.D., University of Zurich, Switzerland
- Errol Colak, M.D., Priscila Crivellaro, University of Toronto, Toronto, ON, Canada
- Rivka R. Colen, M.D., & Aikaterini Kotrotsou, Ph.D., MD Anderson Cancer Center, TX, USA
- Daniel Marcus, Ph.D., & Mikhail Milchenko, Ph.D., & Arash Nazeri, M.D., Washington University School of Medicine in St. Louis, MO, USA
- Hassan Fathallah-Shaykh, M.D., Ph.D., University of Alabama at Birmingham, AL, USA
- Roland Wiest, M.D., University of Bern, Switzerland
- Andras Jakab, M.D., Ph.D., University of Debrecen, Hungary
- Marc-Andre Weber, M.D., Heidelberg University, Germany
- Abhishek Mahajan, M.D., & Ujjwal Baid, Ph.D., Tata Memorial Centre, Mumbai, India, & SGGS Institute of Engineering and Technology, Nanded, India

### Annotation Volunteers

(in order of decreasing data contributions)

- Evan Calabrese, MD, PHD, Department of Radiology & Biomedical Imaging, University of California San Francisco, CA, USA
- Ahmed W. Moawad, MBBS, Mercy Catholic Medical Center, Darby, PA, USA
- Jeffrey Rudie, MD, PHD, Department of Radiology & Biomedical Imaging, University of California San Francisco, CA, USA
- Luiz Otavio Coelho, MD, Diagnóstico Avançado por Imagem, Curitiba, Brazil and Hospital Erasto Gaertner, Curitiba, Brazil
- Olivia McDonnell, Department of Medical Imaging, Gold Coast University Hospital, Southport, Australia
- Elka Miller, MD, Department of Radiology, University of Ottawa, Ottawa, Canada
- Fanny E. Morón, MD, Department of Radiology, Baylor College of Medicine, Houston, Tex, USA
- Mark C. Oswood, MD, PHD, Department of Radiology, Hennepin Healthcare, Minneapolis, MN, USA
- Robert Y. Shih, MD, Uniformed Services University, Bethesda, MD, USA
- Loizos Siakallis, MD, Institute of Neurology, University College London, London, United Kingdom
- Yulia Bronstein, MD, Virtual Radiologic Professionals, LLC - Branson, Eden Prairie, MN, USA
- James R. Mason, DO, MPH, University of Pittsburgh Medical Center, Pittsburg, PA, USA
- Anthony F. Miller, MD, Hahnemann University Hospital Drexel University College of Medicine, PA, USA
- Gagandeep Choudhary, MD, MBMS, Department of Radiology, Oregon Health & Science University, Portland, OR, USA
- Aanchal Agarwal, MBBS, Dr Jones and Partners Medical Imaging, South Australia
- Cristina H. Besada , MD, PHD, Department of Neuroradiology. Hospital Italiano de Buenos Aires, Buenos Aires, Argentina
- Jamal J. Derakhshan, MD, PHD, Mallinckrodt Institute of Radiology, Washington University in St. Louis, MO, USA
- Mariana Cardoso Diogo, MD, Neuroradiology Department, Hospital Garcia de Orta EPE, Almada, Portugal
- Daniel D. Do-Dai, MD, Department of Radiology, Tufts MedicalCenter, Boston, MA, USA.
- Luciano Farage, MD, Centro Universitario Euro-Americana (UNIEURO), Brasília, DF, Brazil
- John L. Go, MD, Department of Radiology, Division of Neuroradiology, University of Southern California, Keck School of Medicine, Los Angeles, CA, USA.
- Mohiuddin Hadi, MD, Radiology (Neuroradiology Section), University of Louisville, Louisville, KY, USA
- Virginia B. Hill, MD, Northwestern University Feinberg School of Medicine, Chicago, IL, USA
- Michael Iv, MD, Stanford Hospital and Clinics, Stanford University, Stanford, CA, USA
- David Joyner, MD, Department of Radiology and Medical Imaging University of Virginia Health System Charlottesville, VA, USA
- Christie Lincoln, MD, Department of Radiology, Baylor College of Medicine, Houston, Tex, USA
- Eyal Lotan, MD, PHD, NYU Langone Medical Center, New York, NY, USA
- Asako Miyakoshi, MD, Kaiser Permanente, San Diego, CA, USA
- Mariana Sanchez-Montaño, MD, Instituto Nacional de Ciencias Medicas y Nutricion, Maxico City, Maxico
- Jaya Nath, MD, Northport VA Medical Center Northport, NY, USA
- Xuan V. Nguyen, MD, PHD, Ohio State University Wexner Medical Center, Columbus, OH, USA
- Manal Nicolas-Jilwan, MD, University of Virginia Medical Center, Charlottesville, VA, USA
- Johanna Ortiz Jimenez, MD, Neuroradiology- Department of Radiology Kingston General Hospital - Queen's University, Kingston, Canada
- Kerem Ozturk, MD, Department of Radiology, University of Minnesota Health,Minneapolis, MN, USA
- Bojan D. Petrovic, MD, NorthShore University HealthSystem, Chicago, IL, USA
- Lubdha M. Shah, MD, University of Utah Health Sciences Center, Salt Lake City, UT, USA
- Chintan Shah, MD, MS, Neuroradiology and Imaging Informatics Imaging Institute, Cleveland Clinic, Cleveland, OH, USA
- Manas Sharma, MD, MBMS, London Health Sciences Centre, London, Ontario, Canada
- Onur Simsek, MD, Dr Abdurrahman Yurtaslan Ankara Oncology Training and Research Hospital, University of Health Sciences, Ankara, Turkey
- Achint K. Singh, MD, University of Texas Health San Antonio, TX, USA
- Salil Soman, MD, MS, Department of Radiology, Beth Israel Deaconess Medical Center, Harvard Medical School, Boston, MA, USA
- Volodymyr Statsevych, MD, Neuroradiology and Imaging Informatics Imaging Institute, Cleveland Clinic, Cleveland, OH, USA
- Brent D. Weinberg, MD, PHD, Emory University, Atlanta, GA, USA
- Robert J. Young, MD, Memorial Sloan Kettering Cancer Center, New York, NY, USA
- Ichiro Ikuta, MD, MMSc, Yale University School of Medicine, Department of Radiology & Biomedical Imaging, New Haven, CT, USA
- Amit K. Agarwal, MD, MBMS, Mayo Clinic, Jacksonville, FL, USA
- Sword Christian Cambron, MD, Dartmouth Hitchcock Medical Center, NH, USA
- Richard Silbergleit, MD, Oakland University William Beaumont School of Medicine, Rochester, MI, USA.
- Alexandru Dusoi, Radiology Department at Klinikum Hochrhein Waldshut-Tiengen, Germany
- Alida A. Postma, MD, PHD, Maastricht University Hospital, Maastricht, The Netherlands
- Laurent Letourneau-Guillon , MSc, Radiology department, Centre Hospitalier de l'Universite de Montreal (CHUM) and Centre de Recherche du CHUM (CRCHUM) Montreal, Quebec, Canada
- Gloria J. Guzmán Pérez-Carrillo, MD, MSc, Mallinckrodt Institute of Radiology, School of Medicine, Washington University, St. Louis, MO, USA
- Atin Saha, MD, Department of Radiology, NewYork-Presbyterian Hospital, Weill Cornell Medical College, New York, NY, USA
- Neetu Soni, MD, MBMS, University of Iowa Hospitals and Clinics, Iowa City, IA, USA
- Greg Zaharchuk, MD, PHD, Department of Radiology Stanford University, Stanford, CA, USA
- Vahe M. Zohrabian, MD, Department of Radiology, Northwell Health, Zucker Hofstra School of Medicine at Northwell, North Shore University Hospital, Hempstead, New York, NY, USA.
- Yingming Chen, MD, Department of Medical Imaging, University of Toronto, ON, Canada
- Milos M. Cekic, MD, University of California Los Angeles, CA, USA
- Akm Rahman, DO, University of Rochester Medical Center,Rochester, NY, USA
- Juan E. Small, MD, Lahey Clinic, Burlington, MA, USA
- Varun Sethi, MD, Temple University Hospital, Philadelphia, PA, USA

### Challenge Organizing Committee

| Name | Institution | Role |
|---|---|---|
| Spyridon Bakas | University of Pennsylvania | Lead & Co-Director |
| Keyvan Farahani | National Cancer Institute | Co-Director |
| Ujjwal Baid | University of Pennsylvania | Co-Organizer |
| Evan Calabrese | University of California San Francisco | Co-Organizer |
| Errol Colak | University of Toronto | Co-Organizer |
| Timothy Bergquist | Sage Bionetworks | Evaluation Co-Lead |
| Michel Bilello | University of Pennsylvania | Clinical Evaluator & Annotation Approver |
| Satyam Ghodasara | University of Pennsylvania | Clinical Evaluator & Approver Coordinator |
| Thomas Schaffter | Sage Bionetworks | Challenge Evaluation Co-Lead |
| Thomas Yu | Sage Bionetworks | Challenge Evaluation Infrastructure |
| Verena Chung | Sage Bionetworks | Challenge Evaluation Infrastructure |
| James Eddy | Sage Bionetworks | Challenge Evaluation Co-Director |
| Jiaxin Zheng | Sage Bionetworks | Challenge Evaluation Project Manager |
| Rong Chai | Sage Bionetworks | Challenge Evaluation Infrastructure |
| Adam Flanders | Thomas Jefferson University Hospital | Co-Organizer |
| Felipe C. Kitamura | Diagnósticos da América SA (DASA) | Co-Organizer |
| Bjoern Menze | University of Zurich | Co-Organizer |
| Suyash Mohan | University of Pennsylvania | Clinical Evaluator & Annotation Approver |
| Luciano M. Prevedello | The Ohio State University Wexner Medical Center | Co-Organizer |
| Jeffrey D. Rudie | University of California San Francisco | Co-Organizer |
| Russell T. Shinohara | University of Pennsylvania | Co-Organizer |
