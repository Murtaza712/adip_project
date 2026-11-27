# ADIP Term Project — VasculoGNN & ETDRS Region-Panel Diabetic Retinopathy Diagnosis

Applied Digital Image Processing (CS/CE 446/452) — Habib University.  
Authors: Muhammad Murtaza & Syed Faraz.

## Repository Structure

```text
.
├── 00_Baseline_VasculoGNN/           # Early ODIR-5K DIP + GATv2 vessel-graph pipeline
│   ├── notebooks/                    # 01 (Audit/IQA) .. 04 (GATv2 classification) + assets/
│   ├── scripts/                      # DIP benchmarking, graph builder, training, test audit, single-image inspector
│   └── results/                      # Held-out ODIR-5K audit CSV & confusion matrix
│
├── 01_Project_Documentation/         # Course deliverables, literature, and presentations
│   ├── 01_Proposal/                  # Proposal PDFs, LaTeX source, rubrics
│   ├── 02_Presentation/              # Beamer presentation slides
│   ├── 03_Literature_Review/         # Referenced papers
│   ├── 04_Ideation_and_Strategy/     # Technical defense & research strategy notes
│   └── 05_Video_Presentation/        # ManimGX presentation scripts, storyboards, and renders
│
├── 02_Paper_Replication_Zedadra2025/ # Faithful replication of Zedadra et al. (IEEE Access 2025)
│   ├── notebooks/                    # 01..04 (APTOS 2019 / MESSIDOR-2) + 05 (ODIR-5K multimodal)
│   └── models/                       # DenseNet-121 & DRdiag GCN/Adaptive Fusion checkpoints + cached features
│
├── 03_Novel_Contribution_GraphMoE/   # 5-stage ordinal Graph-Gated Mixture of Experts experiment
│   ├── notebooks/                    # 01_graph_gated_moe_5stage.ipynb
│   └── models/                       # MoE checkpoint and test predictions
│
├── 04_Novel_Contribution_RegionPanel/# Fovea-centered ETDRS 9-sector MIL & per-sector classifiers
│   ├── code/                         # etdrs_grid.py, feature caching, MIL/Transformer/panel trainers
│   ├── notebooks/                    # 01..04 executed region-panel notebooks
│   ├── models/                       # Pretrained sector heads, MIL/Transformer weights, cached sector features
│   └── results/                      # Saved prediction tensors for evaluation
│
├── dataset/                          # ODIR-5K raw/preprocessed data (gitignored) + graph caches/weights
│   ├── train_dr_5stage.csv / test_dr_5stage.csv
│   ├── retinal_graphs_{train,test,sample}.pt
│   └── vasculogat_{binary,multiclass}.pth
│
└── tools/
    └── notebook_generators/          # Reproducible nbformat generator scripts for notebooks in 00_, 02_, 03_
```

## Notes on Dataset Paths
- **ODIR-5K** (`dataset/ODIR-5K/`, `dataset/preprocessed_images/`, `dataset/full_df.csv`) stays at `dataset/` (gitignored).
- **APTOS 2019 / MESSIDOR-2** raw splits expected by `02_Paper_Replication_Zedadra2025/` and `04_Novel_Contribution_RegionPanel/code/cache_sector_crops.py` live under `02_Paper_Replication_Zedadra2025/dataset/` (gitignored). Pre-extracted DenseNet-121 and DINOv3 sector features are cached in `04_Novel_Contribution_RegionPanel/models/`.
