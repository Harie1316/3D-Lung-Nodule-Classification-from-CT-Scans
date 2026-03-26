# 3D Lung Nodule Classification from CT Scans

A deep learning pipeline for classifying lung nodules vs. non-nodules from 3D CT scan patches using a custom 3D ResNet-18 architecture. Trained and evaluated on the **LUNA16** dataset with 3D Grad-CAM explainability.

## Results

| Metric | Value |
|--------|:---:|
| **Test Accuracy** | **98.6%** |
| **Test F1 Score** | **0.9395** |
| **AUC-ROC** | **0.9921** |
| **Average Precision** | **0.9786** |

### Per-Class Performance

| Class | Precision | Recall | F1 Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| Non-Nodule | 0.9913 | 0.9925 | 0.9919 | 801 |
| Nodule | 0.9439 | 0.9352 | 0.9395 | 108 |

### Confusion Matrix

|  | Predicted Non-Nodule | Predicted Nodule |
|--|:---:|:---:|
| **Actual Non-Nodule** | TN = 795 | FP = 6 |
| **Actual Nodule** | FN = 7 | TP = 101 |

## Architecture

### 3D ResNet-18

A custom ResNet-18 adapted for 3D volumetric input (32×32×32 CT patches, single channel):

```
Input (1×32×32×32)
  → Conv3d(1, 64) + BN + ReLU + MaxPool3d
  → ResBlock Layer 1 (64 channels, 2 blocks)
  → ResBlock Layer 2 (128 channels, 2 blocks, stride 2)
  → ResBlock Layer 3 (256 channels, 2 blocks, stride 2)
  → ResBlock Layer 4 (512 channels, 2 blocks, stride 2)
  → AdaptiveAvgPool3d(1)
  → Dropout(0.5)
  → Linear(512, 2)
```

Each residual block uses 3D convolutions with batch normalisation and skip connections. Total parameters: **33.1M**.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimiser | AdamW (weight decay 1e-4) |
| Learning rate | 3e-4 with warmup + cosine annealing |
| Warmup epochs | 5 |
| Max epochs | 80 (early stopped at 63) |
| Best epoch | 43 (by validation AUC) |
| Batch size | 32 |
| Label smoothing | 0.1 |
| Class weights | [1.0, 3.0] (to handle imbalance) |
| Early stopping patience | 20 epochs |
| Weight initialisation | Kaiming normal (Conv3d), constant (BatchNorm) |

### Handling Class Imbalance

The dataset is heavily imbalanced (721 nodules vs. 5,340 non-nodules, ~1:7.4 ratio). This is addressed through:

- **Weighted cross-entropy loss** with 3× weight on the nodule class
- **WeightedRandomSampler** for balanced mini-batches during training
- **Label smoothing** (0.1) for regularisation

## Dataset

**LUNA16** (Lung Nodule Analysis 2016) — a standard benchmark for pulmonary nodule detection derived from the LIDC-IDRI dataset.

- **6,061 total patches** (32×32×32 voxels)
  - 721 nodule patches
  - 5,340 non-nodule patches
- **Split:** 70% train (4,243) / 15% val (909) / 15% test (909)
- Pre-extracted as `.npy` files from CT scans

## Data Augmentation

3D-specific augmentations applied during training:

- Random 3D rotations (90° increments along each axis)
- Random 3D flips (horizontal, vertical, depth)
- Applied on-the-fly in the data loader

## Explainability: 3D Grad-CAM

The pipeline includes **3D Grad-CAM** (Gradient-weighted Class Activation Mapping) for model interpretability:

- Computes gradient-based attention maps from the final convolutional layer (`layer4`)
- Generates slice-by-slice visualisations overlaying the CT patch with the Grad-CAM heatmap
- Produces examples for both correctly classified nodules and non-nodules

This provides visual evidence of which regions within the 3D volume the model attends to when making its classification decision.

## Pipeline Overview

```
1. Data Loading     → Upload and extract LUNA16 patches (32³ .npy files)
2. Dataset & Split  → 70/15/15 train/val/test with stratification
3. Model            → 3D ResNet-18 with residual connections
4. Training         → AdamW + warmup cosine LR + early stopping
5. Evaluation       → Accuracy, F1, AUC-ROC, AP, confusion matrix
6. Visualisation    → Training curves, ROC curve, precision-recall curve
7. Grad-CAM         → 3D explainability maps for nodule/non-nodule examples
```

## Project Structure

```
├── 3D_Lung_Nodule_Classification_from_CT_Scans.ipynb   # Complete pipeline
├── README.md
```

Outputs generated during execution:
```
LUNA16_Project/
├── models/
│   └── best_resnet3d.pt                    # Best model checkpoint
└── results/
    └── figures/
        ├── training_curves.png             # Loss, accuracy, F1, AUC over epochs
        ├── confusion_matrix.png            # Test set confusion matrix
        ├── roc_curve.png                   # ROC curve with AUC
        ├── precision_recall_curve.png      # PR curve with AP
        ├── gradcam_nodule_*.png            # Grad-CAM visualisations (nodules)
        └── gradcam_nonnodule_*.png         # Grad-CAM visualisations (non-nodules)
```

## How to Run

1. **Prepare data:** Download/extract LUNA16 patches as a `luna16_patches.zip` containing:
   ```
   processed_data/
   ├── nodule/       # .npy files (32×32×32 each)
   └── non_nodule/   # .npy files (32×32×32 each)
   ```

2. Open `3D_Lung_Nodule_Classification_from_CT_Scans.ipynb` in [Google Colab](https://colab.research.google.com/)

3. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)

4. Run Cell 1 — it will prompt you to upload `luna16_patches.zip`

5. Run remaining cells sequentially

6. Total runtime: ~45 minutes on a T4 GPU (training early stops around epoch 63)

## Tech Stack

- **Python** — core language
- **PyTorch** — 3D CNN model, training loop, Grad-CAM
- **NumPy** — volumetric patch handling
- **Scikit-learn** — evaluation metrics, stratified splitting
- **Matplotlib** — training curves, ROC/PR plots, Grad-CAM overlays
