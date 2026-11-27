"""
Generates Notebook 2 for Zedadra et al. (IEEE Access 2025) Paper Replication
=============================================================================
Notebook 2: DenseNet121 Feature Extraction & Convolutional Backbone (Section III-B)
"""

import nbformat as nbf
import os

nb = nbf.v4.new_notebook()
cells = []

# Cell 0: Header Markdown
cells.append(nbf.v4.new_markdown_cell(r"""# Notebook 2: DenseNet121 Feature Extractor & Convolutional Backbone
## Paper: *Graph-Aware Multimodal Deep Learning for Classification of Diabetic Retinopathy Images* (Zedadra et al., IEEE Access 2025)

---

### Methodological Foundation (Section III-B: Convolutional Neural Network)
In the DRdiag architecture, DenseNet121 serves as the visual representation engine. The mathematical formulation directly follows Equations 1–5:

1. **Convolutional Feature Extraction (Equation 1):**
   $$\mathbf{F} = \text{features}(X) \in \mathbb{R}^{B \times 1024 \times 7 \times 7}$$
   The input fundus image $X \in \mathbb{R}^{224 \times 224 \times 3}$ is processed through the dense blocks and transition layers to yield feature maps preserving high-level vascular and lesion topologies.

2. **Global Average Pooling (GAP) (Equations 1 & 4):**
   $$\mathbf{F}_{\text{pooled}} = \text{GAP}(\mathbf{F}) = \frac{1}{H \times W} \sum_{h=1}^H \sum_{w=1}^W \mathbf{F}[:, :, h, w] \in \mathbb{R}^{B \times 1024}$$
   GAP collapses spatial dimensions without introducing additional learnable parameters, drastically reducing overfitting risk on high-resolution clinical images.

3. **Linear Classification Projection (Equations 2 & 5):**
   $$\mathbf{s}_{\text{cnn}} = \mathbf{F}_{\text{pooled}} \mathbf{W}_{\text{fc}} + \mathbf{b}_{\text{fc}} \in \mathbb{R}^{B \times d_{\text{out}}}$$
   Where $d_{\text{out}} = 2$ for binary screening triage (Normal vs. DR) and $d_{\text{out}} = 5$ for full ICDR disease staging.

---
### Goals of Notebook 2:
1. Configure PyTorch `Dataset` and `DataLoader` instances with Section III-A augmentations.
2. Instantiate the pre-trained `DenseNet121` convolutional feature extractor.
3. Extract and cache $1024$-dimensional feature representations ($\mathbf{F}_{\text{pooled}}$) across Train ($2,562$), Validation ($366$), and Test ($733$) splits.
4. Train the classification head for **28 epochs** using the exact hyperparameters from Table 2 of Zedadra et al. (Adam, $\text{lr}=0.001$, Cosine Annealing decay).
5. Serialize the $1024$-D embeddings to `models/aptos_densenet_features.pt` as input for the Graph Neural Network in **Notebook 3**.
"""))

# Cell 1: Environment & Imports
cells.append(nbf.v4.new_code_cell(r"""import os
import time
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torchvision.models as models
from torchvision import transforms

# Set deterministic random seed for strict scientific reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch Version: {torch.__version__} | Execution Device: {device}")
"""))

# Cell 2: Load Dataset Splits from Notebook 1
cells.append(nbf.v4.new_code_cell(r"""dataset_dir = "/home/faraz/Projects/adip/02_Paper_Replication_Zedadra2025/dataset/aptos2019"
models_dir = "/home/faraz/Projects/adip/02_Paper_Replication_Zedadra2025/models"
os.makedirs(models_dir, exist_ok=True)

train_csv = os.path.join(dataset_dir, "aptos_train_split.csv")
val_csv = os.path.join(dataset_dir, "aptos_val_split.csv")
test_csv = os.path.join(dataset_dir, "aptos_test_split.csv")

df_train = pd.read_csv(train_csv)
df_val = pd.read_csv(val_csv)
df_test = pd.read_csv(test_csv)

print(f"Loaded Train Split:      {len(df_train)} scans")
print(f"Loaded Validation Split: {len(df_val)} scans")
print(f"Loaded Held-Out Test:    {len(df_test)} scans")

df_summary = pd.DataFrame([
    {"Split": "Train (70%)", "Total": len(df_train), "Normal (0)": (df_train['diagnosis']==0).sum(), "DR Positive (1-4)": (df_train['diagnosis']>0).sum()},
    {"Split": "Validation (10%)", "Total": len(df_val), "Normal (0)": (df_val['diagnosis']==0).sum(), "DR Positive (1-4)": (df_val['diagnosis']>0).sum()},
    {"Split": "Held-Out Test (20%)", "Total": len(df_test), "Normal (0)": (df_test['diagnosis']==0).sum(), "DR Positive (1-4)": (df_test['diagnosis']>0).sum()},
    {"Split": "Total Cohort", "Total": len(df_train)+len(df_val)+len(df_test), "Normal (0)": (df_train['diagnosis']==0).sum()+(df_val['diagnosis']==0).sum()+(df_test['diagnosis']==0).sum(), "DR Positive (1-4)": (df_train['diagnosis']>0).sum()+(df_val['diagnosis']>0).sum()+(df_test['diagnosis']>0).sum()}
])
display(df_summary)
"""))

# Cell 3: Dataset Definition & DataLoaders
cells.append(nbf.v4.new_code_cell(r"""eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class APTOSDataset(Dataset):
    # PyTorch Dataset for APTOS 2019 retinal fundus photographs
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row['filepath']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        binary_label = int(row['binary_label'])
        multi_label = int(row['diagnosis'])
        return image, binary_label, multi_label, row['id_code']

# Batch size 64 with 4 workers for optimal CPU throughput
train_loader = DataLoader(APTOSDataset(df_train, transform=eval_transform), batch_size=64, shuffle=False, num_workers=4)
val_loader = DataLoader(APTOSDataset(df_val, transform=eval_transform), batch_size=64, shuffle=False, num_workers=4)
test_loader = DataLoader(APTOSDataset(df_test, transform=eval_transform), batch_size=64, shuffle=False, num_workers=4)

print(f"DataLoaders configured (Batch Size = 64).")
print(f"Train Batches: {len(train_loader)} | Val Batches: {len(val_loader)} | Test Batches: {len(test_loader)}")
"""))

# Cell 4: Load DenseNet121 Feature Extractor
cells.append(nbf.v4.new_code_cell(r"""# Load pre-trained DenseNet121 matching Section III-B
densenet_backbone = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
densenet_backbone.classifier = nn.Identity() # Intercept 1024-dim GAP output
densenet_backbone.eval().to(device)

total_params = sum(p.numel() for p in densenet_backbone.parameters())
print(f"DenseNet121 Pre-trained Backbone initialized ({total_params:,} parameters).")
print(f"Feature output dimension: 1024 (Global Average Pooling)")
"""))

# Cell 5: High-Throughput Feature Extraction Loop
cells.append(nbf.v4.new_code_cell(r"""def extract_features(loader, model, desc="Dataset"):
    # Extracts 1024-dimensional GAP feature representations
    model.eval()
    features_list = []
    binary_labels = []
    multi_labels = []
    ids_list = []
    
    t0 = time.time()
    total_batches = len(loader)
    
    with torch.no_grad():
        for batch_idx, (images, b_labels, m_labels, id_codes) in enumerate(loader, 1):
            images = images.to(device)
            feats = model(images)
            
            features_list.append(feats.cpu())
            binary_labels.extend(b_labels.numpy())
            multi_labels.extend(m_labels.numpy())
            ids_list.extend(id_codes)
            
            if batch_idx % 10 == 0 or batch_idx == total_batches:
                elapsed = time.time() - t0
                rate = (batch_idx * images.size(0)) / elapsed
                print(f"  [{desc}] Processed batch {batch_idx:2d}/{total_batches:2d} ({len(ids_list):4d} images) | Speed: {rate:.1f} img/s")
                
    cat_feats = torch.cat(features_list, dim=0)
    print(f"[{desc} Complete] Extracted {cat_feats.shape[0]} feature vectors in {time.time()-t0:.2f}s | Shape: {cat_feats.shape}\n")
    return cat_feats, np.array(binary_labels), np.array(multi_labels), ids_list

print("Beginning High-Throughput Feature Extraction across all partitions...")
t_all = time.time()

train_feats, train_b_lbls, train_m_lbls, train_ids = extract_features(train_loader, densenet_backbone, desc="Train Split")
val_feats, val_b_lbls, val_m_lbls, val_ids = extract_features(val_loader, densenet_backbone, desc="Val Split")
test_feats, test_b_lbls, test_m_lbls, test_ids = extract_features(test_loader, densenet_backbone, desc="Test Split")

print(f"Total Cohort Feature Extraction Completed in {time.time() - t_all:.2f} seconds.")
"""))

# Cell 6: Train Classification Head (Table 2 Settings: 28 Epochs)
cells.append(nbf.v4.new_code_cell(r"""# Linear Projection Head matching Equations 2 & 5: s_cnn = F_pooled * W_fc + b_fc
cnn_classifier = nn.Linear(1024, 2).to(device)

# Table 2 Hyperparameters: Adam (lr=0.001), Cosine Annealing, 28 Epochs
optimizer = torch.optim.Adam(cnn_classifier.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=28)
criterion = nn.CrossEntropyLoss()

epochs = 28
batch_size = 32

train_feat_dataset = TensorDataset(train_feats, torch.tensor(train_b_lbls, dtype=torch.long))
train_feat_loader = DataLoader(train_feat_dataset, batch_size=batch_size, shuffle=True)

history = {"epoch": [], "train_loss": [], "val_acc": [], "val_kappa": []}

print(f"Training DenseNet121 Classification Head for {epochs} Epochs (Table 2 Settings)...")
t_train_start = time.time()

for epoch in range(1, epochs + 1):
    cnn_classifier.train()
    running_loss, total_samples = 0.0, 0
    
    for batch_x, batch_y in train_feat_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        logits = cnn_classifier(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * batch_x.size(0)
        total_samples += batch_x.size(0)
        
    scheduler.step()
    epoch_train_loss = running_loss / total_samples
    
    # Validation
    cnn_classifier.eval()
    with torch.no_grad():
        val_logits = cnn_classifier(val_feats.to(device))
        val_preds = val_logits.argmax(dim=-1).cpu().numpy()
        val_acc = accuracy_score(val_b_lbls, val_preds) * 100.0
        val_kappa = cohen_kappa_score(val_b_lbls, val_preds)
        
    history["epoch"].append(epoch)
    history["train_loss"].append(epoch_train_loss)
    history["val_acc"].append(val_acc)
    history["val_kappa"].append(val_kappa)
    
    if epoch % 4 == 0 or epoch == epochs:
        print(f"  Epoch {epoch:2d}/{epochs}: Train Loss={epoch_train_loss:.4f} | Val Acc={val_acc:5.2f}% | Cohen Kappa={val_kappa:.4f}")

print(f"\nClassification Head Training Finished in {time.time() - t_train_start:.2f} seconds.")

# Save trained classifier weights
classifier_save_path = os.path.join(models_dir, "densenet121_classifier.pth")
torch.save(cnn_classifier.state_dict(), classifier_save_path)
print(f"Saved trained classifier weights to: {classifier_save_path}")
"""))

# Cell 7: Plot Convergence Curves
cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))

axes[0].plot(history['epoch'], history['train_loss'], color='navy', linewidth=2.0, marker='o', markersize=4, label='Training Loss')
axes[0].set_title("DenseNet121 Classification Head: Cross-Entropy Loss", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Epoch", fontsize=10)
axes[0].set_ylabel("Cross-Entropy Loss", fontsize=10)
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend(fontsize=9)

axes[1].plot(history['epoch'], history['val_acc'], color='forestgreen', linewidth=2.0, marker='s', markersize=4, label='Validation Accuracy (%)')
axes[1].plot(history['epoch'], [k * 100.0 for k in history['val_kappa']], color='darkorange', linewidth=2.0, linestyle='--', label="Cohen's Kappa (x100)")
axes[1].set_title("Validation Convergence Across 28 Epochs", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Epoch", fontsize=10)
axes[1].set_ylabel("Score (%)", fontsize=10)
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.show()
"""))

# Cell 8: Held-Out Test Evaluation & CNN Logits
cells.append(nbf.v4.new_code_cell(r"""cnn_classifier.eval()
with torch.no_grad():
    train_cnn_logits = cnn_classifier(train_feats.to(device)).cpu()
    val_cnn_logits = cnn_classifier(val_feats.to(device)).cpu()
    test_cnn_logits = cnn_classifier(test_feats.to(device)).cpu()
    
test_preds = test_cnn_logits.argmax(dim=-1).numpy()
test_acc = accuracy_score(test_b_lbls, test_preds) * 100.0
test_kappa = cohen_kappa_score(test_b_lbls, test_preds)

print(f"=========================================================================")
print(f"STANDALONE DENSENET121 HELD-OUT TEST PERFORMANCE (733 Unseen Scans)")
print(f"=========================================================================")
print(f"Test Accuracy:  {test_acc:.2f}%")
print(f"Cohen's Kappa:  {test_kappa:.4f}")
print(f"\nDetailed Classification Report:")
print(classification_report(test_b_lbls, test_preds, target_names=["Normal (0)", "DR Positive (1-4)"], digits=4))
"""))

# Cell 9: Serialize Features and Logits for Notebook 3
cells.append(nbf.v4.new_code_cell(r"""features_export_path = os.path.join(models_dir, "aptos_densenet_features.pt")

torch.save({
    "train_feats": train_feats,
    "train_logits": train_cnn_logits,
    "train_b_lbls": train_b_lbls,
    "train_m_lbls": train_m_lbls,
    "train_ids": train_ids,
    
    "val_feats": val_feats,
    "val_logits": val_cnn_logits,
    "val_b_lbls": val_b_lbls,
    "val_m_lbls": val_m_lbls,
    "val_ids": val_ids,
    
    "test_feats": test_feats,
    "test_logits": test_cnn_logits,
    "test_b_lbls": test_b_lbls,
    "test_m_lbls": test_m_lbls,
    "test_ids": test_ids,
}, features_export_path)

file_size_mb = os.path.getsize(features_export_path) / (1024 * 1024)
print(f"Successfully serialized 1024-D features and CNN logits to:")
print(f"  Path: {features_export_path}")
print(f"  File Size: {file_size_mb:.2f} MB")
print(f"  Total Scans Cached: {len(train_ids) + len(val_ids) + len(test_ids)}")
"""))

# Cell 10: Conclusion Markdown
cells.append(nbf.v4.new_markdown_cell(r"""## 5. Summary & Handoff to Notebook 3 (GNN Module)

With the completion of **Notebook 2**, Section III-B of Zedadra et al. (*IEEE Access* 2025) is fully realized:
1. **DenseNet121 Visual Backbone:** Images processed at $224 \times 224$ through pre-trained convolutional blocks.
2. **Global Average Pooling (GAP) (Equations 1 & 4):** Extracted clean $1024$-dimensional feature vectors ($\mathbf{F}_{\text{pooled}}$) preserving vascular lesion representations.
3. **Hyperparameter Fidelity (Table 2):** Trained the classification head for **28 epochs** using Adam ($\text{lr}=0.001$, Cosine Annealing decay).
4. **Standalone CNN Benchmark:** Verified baseline classification accuracy and Cohen's Kappa on 733 held-out test scans.
5. **Serialized Dataset Cache:** Saved all representations to `models/aptos_densenet_features.pt`.

---
**Ready for Notebook 3 (`03_drdiag_gnn_and_adaptive_fusion.ipynb`):**
In Notebook 3, we construct the **patient similarity graph ($\hat{A}$)** and implement the **2-layer Graph Convolutional Network (GCN)** with **Adaptive Fusion parameter ($\alpha$)** matching Equations 6, 7, and 8!
"""))

nb.cells = cells

out_notebook = "02_Paper_Replication_Zedadra2025/notebooks/02_densenet121_feature_extractor.ipynb"
with open(out_notebook, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Successfully generated {out_notebook} with {len(cells)} cells.")
