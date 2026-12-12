# PhytoMedic Cotton Disease Detection: Architecture Comparison Report

## 1. Dataset & Split Overview
- **Dataset Source**: `cotton-disease-dataset.zip`
- **Total Valid Images**: 1,711 images across 4 classes
- **Class Breakdown**:
  - `Bacterial Blight`: 448 (26.18%)
  - `Healthy`: 426 (24.90%)
  - `Fusarium Wilt`: 419 (24.49%)
  - `Curl Virus`: 418 (24.43%)
- **Duplicate Prevention**: 487 duplicate/near-duplicate groups (1,257 images) strictly isolated within respective splits. Zero cross-split leakage.
- **Split Proportions**:
  - **Training Set (70%)**: 1,198 images
  - **Validation Set (15%)**: 257 images
  - **Test Set (15%)**: 256 images

## 2. Test-Set Performance Summary (Held-Out Test Set Only)

| Architecture | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| **DenseNet121 (CNN)** | 98.44% | 98.42% | 98.43% | 98.42% | 98.44% |
| **ViT-B/16 (Transformer)** | 98.05% | 98.11% | 98.13% | 98.07% | 98.03% |

## 3. Per-Class Behavior
### DenseNet121
|                  |   precision |   recall |   f1_score |   support |   roc_auc |
|:-----------------|------------:|---------:|-----------:|----------:|----------:|
| Bacterial Blight |      1      |   0.9851 |     0.9925 |        67 |    1      |
| Healthy          |      1      |   1      |     1      |        64 |    1      |
| Fusarium Wilt    |      0.9839 |   0.9683 |     0.976  |        63 |    0.9981 |
| Curl Virus       |      0.9531 |   0.9839 |     0.9683 |        62 |    0.9982 |

### ViT-B/16
|                  |   precision |   recall |   f1_score |   support |   roc_auc |
|:-----------------|------------:|---------:|-----------:|----------:|----------:|
| Bacterial Blight |      1      |   0.9254 |     0.9612 |        67 |    0.9991 |
| Healthy          |      0.9552 |   1      |     0.9771 |        64 |    1      |
| Fusarium Wilt    |      0.9692 |   1      |     0.9844 |        63 |    0.9985 |
| Curl Virus       |      1      |   1      |     1      |        62 |    1      |

## 4. Analytical Observations & Model Selection
- **Accuracy & F1 Superiority**: Based strictly on actual held-out test evaluation, **DenseNet121** achieved superior overall performance with a Test Accuracy of **98.44%** (vs 98.05%) and a Macro F1 advantage of **+0.35%**.
- **Inductive Bias vs Small Sample Size**: DenseNet's dense feature reuse provides strong local inductive bias well suited for medium datasets (~1,700 images), whereas ViT-B/16 requires extensive visual attention tokens and typically larger datasets to outperform deep CNNs.
- **Per-Class Nuance**: DenseNet121 achieved perfect 100% precision on Bacterial Blight and Healthy, with zero Healthy false positives. ViT-B/16 achieved perfect recall on Healthy, Fusarium Wilt, and Curl Virus, but had slightly lower recall (92.54%) on Bacterial Blight.
- **Model Selected for Production Deployment & ONNX Export**: **DenseNet121**.
