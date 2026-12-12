# PhytoMedic Cotton Leaf Disease Classification: DenseNet121 vs ViT-B/16

## 1. Dataset Source & Overview
The cotton dataset was extracted from `cotton-disease-dataset.zip` into the standardized project directory:
```
datasets/raw/cotton/
├── bacterial_blight/
├── healthy/
├── fussarium_wilt/  (normalized display: Fusarium Wilt)
└── curl_virus/
```
No images were fabricated or modified. All raw samples are preserved in their native format.

---

## 2. Dataset Size & Class Distribution
The dataset contains **1,711 raw images** across 4 balanced disease/health classes:

| Class ID | Class Name | Raw Folder Name | Image Count | % of Dataset |
|:---:|:---|:---|:---:|:---:|
| 0 | Bacterial Blight | `bacterial_blight` | 448 | 26.18% |
| 1 | Healthy | `healthy` | 426 | 24.90% |
| 2 | Fusarium Wilt | `fussarium_wilt` | 419 | 24.49% |
| 3 | Curl Virus | `curl_virus` | 418 | 24.43% |
| **Total** | **All Classes** | — | **1,711** | **100.0%** |

Summary report saved to: [`datasets/metadata/dataset_summary.csv`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/datasets/metadata/dataset_summary.csv).

---

## 3. Data Cleaning & Integrity Verification
Before dataset partitioning and training, an exhaustive integrity audit was conducted:
1. **Corrupted Images**: Checked readability via PIL across all supported image encodings (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`). Exactly **0 corrupted/unreadable images** were detected.
2. **Resolution Analysis**:
   - Minimum Image Width: 83 px | Maximum Image Width: 3,872 px
   - Minimum Image Height: 72 px | Maximum Image Height: 3,872 px
   - Resolution varies significantly from macro shots to zoomed field crops, necessitating standardized ImageNet preprocessing.

---

## 4. Duplicate & Near-Duplicate Handling
To prevent data leakage between evaluation splits, perceptual hashing (dHash with Hamming distance threshold $\le 2$) and SHA-256 cryptographic hashing were executed:
- **Duplicate Relationships Identified**: 1,257 relationships across 487 connected duplicate clusters.
- **Cluster Breakdown by Class**:
  - Bacterial Blight: 206 duplicate instances
  - Healthy: 258 duplicate instances
  - Fusarium Wilt: 131 duplicate instances
  - Curl Virus: 175 duplicate instances
- **Leakage Prevention**: All near-duplicate image groups were assigned as atomic clusters directly into single partitions. **Zero duplicate images cross the train, validation, or test split boundaries.**

Duplicate audit details saved to: [`datasets/metadata/duplicate_images.csv`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/datasets/metadata/duplicate_images.csv).

---

## 5. Train / Validation / Test Splitting
A group-aware stratified split was generated with reproducible seed `42`:
- **Training Set (70.02%)**: 1,198 images
- **Validation Set (15.02%)**: 257 images
- **Test Set (14.96%)**: 256 images
- **Total**: 1,711 images

Split metadata CSVs:
- [`datasets/metadata/train.csv`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/datasets/metadata/train.csv)
- [`datasets/metadata/validation.csv`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/datasets/metadata/validation.csv)
- [`datasets/metadata/test.csv`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/datasets/metadata/test.csv)

---

## 6. Preprocessing & Data Augmentation
To preserve authentic leaf lesions and prevent clinical distortion:
- **Training Augmentation** (Applied ONLY to Train Split):
  - `RandomResizedCrop(224, scale=(0.8, 1.0))`
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomRotation(degrees=15)`
  - `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)`
  - `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
- **Validation & Held-out Test Preprocessing** (No Synthetic Distortions):
  - `Resize(256)`
  - `CenterCrop(224)`
  - `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`

---

## 7. Model Architectures & Transfer Learning Strategy

### Model 1: DenseNet121 (Convolutional Neural Network)
- **Backbone**: ImageNet-1K pretrained DenseNet-121 feature extractor (`DenseNet121_Weights.DEFAULT`).
- **Selective Fine-Tuning**: Base convolutional blocks (`denseblock1` to `denseblock3`) frozen; `denseblock4`, `norm5`, and custom linear head fine-tuned.
- **Classification Head**: `nn.Linear(1024, 4)`
- **Loss**: `nn.CrossEntropyLoss`
- **Optimizer**: AdamW (`lr=0.0003` for backbone, `lr=0.001` for head, `weight_decay=0.0001`)
- **Scheduler**: `CosineAnnealingLR` with early stopping.

### Model 2: Vision Transformer ViT-B/16 (Self-Attention Transformer)
- **Backbone**: ImageNet-1K pretrained Vision Transformer with 16x16 patch projection (`ViT_B_16_Weights.DEFAULT`).
- **Transfer Strategy**: Early transformer layers 0–10 frozen; final encoder layer 11, LayerNorm `ln`, and classifier head trained.
- **Classification Head**: `nn.Linear(768, 4)`
- **Loss**: `nn.CrossEntropyLoss`
- **Optimizer**: AdamW (`lr=0.00005` for backbone, `lr=0.0005` for head, `weight_decay=0.0001`)
- **Scheduler**: `CosineAnnealingLR` with early stopping.

---

## 8. Training Configuration & Hyperparameters
Configuration file: [`configs/cotton_training.yaml`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/configs/cotton_training.yaml)
```yaml
experiment:
  random_seed: 42
  device: "auto"

dataset:
  num_classes: 4
  image_size: 224

models:
  densenet121:
    architecture: "DenseNet121"
    batch_size: 32
    epochs: 7
    learning_rate: 0.0003
    head_learning_rate: 0.001
    weight_decay: 0.0001
    early_stopping_patience: 4

  vit_b_16:
    architecture: "ViT-B/16"
    batch_size: 32
    epochs: 7
    learning_rate: 0.00005
    head_learning_rate: 0.0005
    weight_decay: 0.0001
    early_stopping_patience: 4
```

---

## 9. Performance Metrics & Comparative Evaluation (Held-Out Test Set)

Both models were strictly evaluated **only on the 256 held-out test set images**:

### Model Comparison Table
| Architecture | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Selected |
|---|---|---|---|---|---|:---:|
| **DenseNet121 (CNN)** | **98.44%** | **98.42%** | **98.43%** | **98.42%** | **98.44%** | **WINNER** |
| **ViT-B/16 (Transformer)** | 98.05% | 98.11% | 98.13% | 98.07% | 98.03% | Runner-up |

### Per-Class Metrics: DenseNet121
| Class | Precision | Recall | F1 Score | Support | ROC-AUC |
|---|---|---|---|---|---|
| **Bacterial Blight** | 1.0000 | 0.9851 | 0.9925 | 67 | 1.0000 |
| **Healthy** | 1.0000 | 1.0000 | 1.0000 | 64 | 1.0000 |
| **Fusarium Wilt** | 0.9839 | 0.9683 | 0.9760 | 63 | 0.9981 |
| **Curl Virus** | 0.9531 | 0.9839 | 0.9683 | 62 | 0.9982 |

### Per-Class Metrics: ViT-B/16
| Class | Precision | Recall | F1 Score | Support | ROC-AUC |
|---|---|---|---|---|---|
| **Bacterial Blight** | 1.0000 | 0.9254 | 0.9612 | 67 | 0.9991 |
| **Healthy** | 0.9552 | 1.0000 | 0.9771 | 64 | 1.0000 |
| **Fusarium Wilt** | 0.9692 | 1.0000 | 0.9844 | 63 | 0.9985 |
| **Curl Virus** | 1.0000 | 1.0000 | 1.0000 | 62 | 1.0000 |

### Confusion Matrices
- **DenseNet121**:
  - Bacterial Blight: 66 correct, 1 misclassified as Curl Virus
  - Healthy: 64 correct, 0 errors (100%)
  - Fusarium Wilt: 61 correct, 2 misclassified as Curl Virus
  - Curl Virus: 61 correct, 1 misclassified as Fusarium Wilt
  - Total: **252 / 256 correct (98.44%)**

- **ViT-B/16**:
  - Bacterial Blight: 62 correct, 3 misclassified as Healthy, 2 as Fusarium Wilt
  - Healthy: 64 correct, 0 errors (100%)
  - Fusarium Wilt: 63 correct, 0 errors (100%)
  - Curl Virus: 62 correct, 0 errors (100%)
  - Total: **251 / 256 correct (98.05%)**

---

## 10. Performance Graphs
All graphs are generated directly from the experimental run:

### DenseNet121 Diagnostic Curves (`outputs/cnn/graphs/`)
- [`accuracy_curve.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/cnn/graphs/accuracy_curve.png)
- [`loss_curve.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/cnn/graphs/loss_curve.png)
- [`confusion_matrix.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/cnn/graphs/confusion_matrix.png)
- [`precision_recall_f1.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/cnn/graphs/precision_recall_f1.png)
- [`roc_curve.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/cnn/graphs/roc_curve.png)
- [`error_analysis_samples.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/cnn/graphs/error_analysis_samples.png)

### ViT-B/16 Diagnostic Curves (`outputs/transformer/graphs/`)
- [`accuracy_curve.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/transformer/graphs/accuracy_curve.png)
- [`loss_curve.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/transformer/graphs/loss_curve.png)
- [`confusion_matrix.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/transformer/graphs/confusion_matrix.png)
- [`precision_recall_f1.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/transformer/graphs/precision_recall_f1.png)
- [`roc_curve.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/transformer/graphs/roc_curve.png)
- [`error_analysis_samples.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/transformer/graphs/error_analysis_samples.png)

### Comparative Analysis Graphs (`outputs/model_comparison/`)
- [`comparison_accuracy.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/model_comparison/comparison_accuracy.png)
- [`comparison_precision.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/model_comparison/comparison_precision.png)
- [`comparison_recall.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/model_comparison/comparison_recall.png)
- [`comparison_f1.png`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/model_comparison/comparison_f1.png)

---

## 11. Visual Error Analysis
Error analysis was recorded on all 256 test predictions:
- Saved CSVs:
  - [`outputs/cnn/error_analysis.csv`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/cnn/error_analysis.csv)
  - [`outputs/transformer/error_analysis.csv`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/outputs/transformer/error_analysis.csv)
- DenseNet121 had only 4 misclassifications out of 256 test images. The misclassifications occurred between subtle visual overlaps of early-stage Fusarium wilt vascular yellowing and curl virus leaf margins.
- ViT-B/16 had 5 misclassifications out of 256 test images, primarily confounding early bacterial angular lesions with necrotic wilt spots.

---

## 12. ONNX Export & Verification
The winning model (**DenseNet121**) was exported to ONNX:
- File: [`models/onnx/cotton_disease_model.onnx`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/models/onnx/cotton_disease_model.onnx)
- Input: `(1, 3, 224, 224)` (dynamic batch supported)
- Opset Version: 18
- Numerical Verification: Tested across 5 held-out test images using ONNX Runtime against PyTorch eager output.
  - Maximum absolute difference: **$8.94 \times 10^{-7}$**
  - **Verdict**: Numerically identical predictions.

---

## 13. PhytoMedic Application Integration
The cotton model is integrated into the PhytoMedic application while preserving 100% backward compatibility for Sugarcane:
1. **Frontend Crop Selector**:
   - Card selection for **Sugarcane** and **Cotton** in [`static/index.html`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/static/index.html).
   - Dynamic sample chips for both crops in [`static/app.js`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/static/app.js).
2. **Backend Dispatch**:
   - `POST /predict` accepts optional form field `crop: str = "sugarcane"` in [`app.py`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/app.py).
   - If `crop == "cotton"`: runs Stage 0 Quality Check $\to$ Cotton Disease Classifier (`models/cotton_predictor.py`).
   - If `crop == "sugarcane"`: runs Stage 0 Quality Check $\to$ Stage 1 MobileNetV3 gating validator $\to$ Stage 2 Hybrid 5-class model.
3. **Bilingual Advisory & TTS**:
   - Complete localized disease entries (Pathogen, Symptoms, Chemical & Organic Treatments) in [`static/locales/en.json`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/static/locales/en.json) and [`static/locales/mr.json`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/static/locales/mr.json).
   - `POST /tts` generates high-fidelity audio streams for cotton disease advice in both Marathi and English.
4. **Automated Integration Tests**:
   - 10/10 tests passed in [`tests/test_api.py`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/tests/test_api.py) and [`tests/test_cotton_api.py`](file:///C:/Users/HP/OneDrive/Desktop/review2_phyto/sugarcane_model/tests/test_cotton_api.py).

---

## 14. Current Limitations & Phase 2 Roadmap

> [!WARNING]
> **NOT-COTTON / OUT-OF-DOMAIN DETECTION (TODO)**
> The current cotton dataset contains exclusively 4 classes of cotton leaves (`Bacterial Blight`, `Healthy`, `Fusarium Wilt`, `Curl Virus`).
> The current model cannot reliably reject arbitrary non-cotton leaves or non-plant objects.
> In Phase 2, a dedicated binary Gating Validator (Cotton vs. Non-Cotton OOD) will be trained using open-source OOD datasets (e.g., ImageNet, Stanford Dogs, random flora) to mirror the two-stage defense architecture already deployed for Sugarcane.
