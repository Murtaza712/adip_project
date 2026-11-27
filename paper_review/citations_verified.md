# Verified Literature Audit (`paper_review/`)

Every claim below is backed by a legal, open-access PDF stored in `originals/` and a highlighted, callout-annotated copy in `annotated/`. No numbers are estimated or unverified.

---

## Pillar 1: Standalone CNN Benchmarks (`01_standalone_cnn/`)

| Paper | Venue / Year | DOI / ID | Dataset & Task | Backbone Regime | Verified Metric (Exact Page / Table) | Annotated PDF |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bodapati et al.** | *Electronics* (2020) | `10.3390/electronics9060914` | **APTOS 2019** Binary DR (`1,857` DR+ vs. `1,805` No-DR) | **100% Frozen ImageNet CNNs** (Xception, VGG16, NASNet, InceptionResNetV2) | **p. 12, Tables 3 & 4:** Xception+MLP `96.00%`, SVM(linear) `96.18%`, LogReg `96.45%`, DNN `97.14%–97.41%` (blended multi-CNN `97.92%`, p. 14 Table 8) | [Bodapati_2020_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/01_standalone_cnn/annotated/Bodapati_2020_Electronics_Frozen_ConvNet_APTOS_ANNOTATED.pdf) |
| **Chaturvedi et al.** | *arXiv* (2020) | `arXiv:2004.06334` | **APTOS 2019** (5-class DR) | Fine-tuned **DenseNet-121** | **pp. 8–9, Table 6:** Single-label `94.44%` accuracy (`87%` recall); multi-label `96.51%` accuracy | [ArXiv2004_06334_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/01_standalone_cnn/annotated/ArXiv2004_06334_APTOS_CNN_ANNOTATED.pdf) |
| **Voets et al.** | *PLOS ONE* (2019) | `10.1371/journal.pone.0217541` | **Messidor-2** External Zero-Shot (trained on Kaggle EyePACS) | Fine-tuned **Inception-v3** | **p. 7, Table 1:** **`0.853` AUC** on Messidor-2 (`81.8%` sens / `71.2%` spec at high-sens; `68.7%` sens / `88.5%` spec at high-spec) | [Voets_2019_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/01_standalone_cnn/annotated/Voets_2019_PLOSONE_Reproduction_DR_ANNOTATED.pdf) |
| **Zedadra et al.** | *IEEE Access* (2025) | `10.1109/ACCESS.2025.3547052` | **APTOS 2019 & Messidor-2** | Transductive GNN (DRDiag) vs. ViT / CNN baselines | **p. 10, Sec. V:** DRDiag `98.0%` APTOS / `97.6%` Messidor-2; compares against ViT (`89.7%` APTOS / `96.9%` Messidor-2) & federated ViT (`79%` / `0.83` AUC) | [Zedadra_2025_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/01_standalone_cnn/annotated/Zedadra_2025_IEEEAccess_DRDiag_ANNOTATED.pdf) |
| **Zhou et al. (RETFound)** | *Nature* (2023) | `10.1038/s41586-023-06555-x` | **APTOS 2019 & Messidor-2** (internal & external) | Foundation ViT vs. ImageNet-pretrained baselines | **pp. 2, 4:** Benchmarks ImageNet-pretrained models vs. retinal SSL across APTOS 2019 & Messidor-2; highlights anatomical structures (optic nerve, vessels) for generalizability | [Zhou_2023_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/01_standalone_cnn/annotated/Zhou_2023_Nature_RETFound_ANNOTATED.pdf) |

**How our controlled internal baseline compares:**
- Our own **100% frozen DenseNet-121 whole-image baseline** on the exact same split achieves **`95.91%`** on APTOS 2019 (`733` held-out) and **`77.81%`** on Messidor-2 Ref DR (5-fold CV) / **`0.7587` AUROC** external zero-shot.
- Our **Unmasked OD-Canonicalized ETDRS Global–Local MIL** (same frozen DenseNet-121, zero fine-tuning, zero transductive graph leakage) raises this to **`97.14%`** on APTOS (`+1.23 pp`), **`86.87%`** on Messidor-2 Ref DR (`+9.06 pp`), and **`0.8541` AUROC** external zero-shot on Messidor-2 (`+0.0954` AUROC — matching Voets et al.'s fine-tuned EyePACS Inception-v3 `0.853` AUC without ever fine-tuning the backbone).

---

## Pillar 2: Multiple Instance Learning (MIL) for DR (`02_mil_dr/`)

| Paper | Venue / Year | DOI | Bag Construction | Datasets & Key Findings (Exact Page / Table) | Annotated PDF |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Papadopoulos et al.** | *Scientific Reports* (2021) | `10.1038/s41598-021-93632-8` | **Regular (unaligned) grid** patches | **pp. 8–9:** Attention-based MIL on Messidor-2 & Kaggle; evaluates patch attention heatmaps on **IDRiD** (`80/81` pixel-annotated images) using a regular grid (not anatomically anchored to ETDRS) | [Papadopoulos_2021_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/02_mil_dr/annotated/Papadopoulos_2021_SciRep_Interpretable_MIL_DR_ANNOTATED.pdf) |
| **Yang et al. (TMIL)** | *IEEE Access* (2024) | `10.1109/ACCESS.2024.3372053` | Uniform patch bags + ViT Global Instance Computing Block | **pp. 5, 7 (Tables 2, 5, 6):** Evaluates on APTOS & Messidor-1; explicitly shows simple MIL without global context underperforms (`TMILv1`), and unmodified CNNs on Messidor-1 score `80.3%` (Xception) / `81.9%` (MobileNetV3) | [Yang_2024_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/02_mil_dr/annotated/Yang_2024_IEEEAccess_TMIL_DR_ANNOTATED.pdf) |
| **Quellec et al.** | *Medical Image Analysis* (2012) | `10.1016/j.media.2012.06.003` | Multiscale image patches | **p. 9:** Foundational MIL framework for DR screening on Messidor trained from image-level labels without lesion-level masks | [Quellec_2012_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/02_mil_dr/annotated/Quellec_2012_MedIA_MIL_DR_Screening_ANNOTATED.pdf) |

**Key distinction of our work vs. prior MIL-for-DR:** Prior MIL methods (`Papadopoulos 2021`, `Yang 2024`, `Quellec 2012`) construct bags from **unaligned regular/uniform grids**. None anchor the bag to the **fovea**, canonicalize orientation along the **fovea–optic disc axis**, or output directly interpretable **9-sector ETDRS clinical reports**.

---

## Pillar 3: Clinical Validation of the 9-Sector ETDRS Grid (`03_etdrs_clinical_standard/`)

| Paper | Venue / Year | DOI | Clinical Evidence Verified (Exact Page) | Annotated PDF |
| :--- | :--- | :--- | :--- | :--- |
| **Abràmoff et al.** | *npj Digital Medicine* (2018) | `10.1038/s41746-018-0040-6` | **pp. 1, 5:** FDA pivotal trial for autonomous DR diagnosis anchored directly on the **ETDRS** clinical grading standard and macular edema assessment | [Abramoff_2018_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/03_etdrs_clinical_standard/annotated/Abramoff_2018_npjDigitMed_Pivotal_DR_ETDRS_ANNOTATED.pdf) |
| **Oh et al.** | *J. Imaging Informatics in Medicine* (2026) | `10.1007/s10278-026-02259-6` | **pp. 1, 6:** Explicitly demonstrates that variability in fundus image orientation and retinal coverage complicates quantitative regional analysis, motivating **automated fovea + optic disc landmark detection and standardized ETDRS retinal zoning** | [Springer_2026_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/03_etdrs_clinical_standard/annotated/Springer_2026_Retinal_Landmark_Zoning_ETDRS_ANNOTATED.pdf) |
| **Willmann et al.** | *PLOS ONE* (2012) | `10.1371/journal.pone.0036155` | **p. 5:** Explicitly defines **Clinically Significant Macular Edema (CSME)** in terms of the **foveal ETDRS subfield** (`500 um` from macular center) and **inner ETDRS subfields** (1 disc diameter from macular center) | [PLOSONE_2012_ANNOTATED.pdf](file:///home/faraz/Projects/adip/paper_review/03_etdrs_clinical_standard/annotated/PLOSONE_2012_ETDRS_9Subfields_Macula_ANNOTATED.pdf) |

**Foundational clinical reference (to cite in bibliography alongside the open-access papers above):**
- Early Treatment Diabetic Retinopathy Study Research Group. *Grading Diabetic Retinopathy from Stereoscopic Color Fundus Photographs—An Extension of the Modified Airlie House Classification: ETDRS Report Number 10.* **Ophthalmology**, 1991; 98(5):786–806.
