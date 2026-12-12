# 🌿 PhytoMedic: Multi-Crop Plant Disease Diagnosis System

PhytoMedic is an AI-powered agronomic diagnostic framework designed for precision crop pathology. It provides hierarchical two-stage leaf disease detection, out-of-domain (OOD) validation, high-accuracy classification across **Sugarcane**, **Cotton**, and **Soybean**, and multi-lingual voice advisories for farmers.

---

## 📁 Project Directory Structure

```
PhytoMedic/
│
├── app/                        # Application core package
│   ├── api/                    # FastAPI routes, schemas, and endpoints
│   │   ├── app.py              # Main API server & lifespan events
│   │   └── schemas.py          # Pydantic request/response data contracts
│   ├── config/                 # Crop & training configurations
│   │   ├── sugarcane_config.py # PhytoMedicConfig dataclass
│   │   ├── cotton_training.yaml# Cotton hyperparameter configuration
│   │   └── soybean_training.yaml# Soybean hyperparameter configuration
│   ├── inference/              # Unified inference engines
│   │   ├── sugarcane_predictor.py # PhytoMedicPredictor (Hybrid CNN-Transformer)
│   │   ├── cotton_predictor.py    # CottonPredictor (DenseNet121 / ONNX)
│   │   └── soybean_predictor.py   # SoybeanPredictor (DenseNet121 / ViT-B/16)
│   ├── models/                 # PyTorch neural network architectures
│   │   ├── hybrid_model.py     # Option A (CNN + Transformer) for Sugarcane
│   │   ├── densenet_baseline.py# DenseNet121 baseline architecture
│   │   └── sugarcane_validator.py# MobileNetV3-Small binary gating validator
│   └── services/               # Modular application services
│       ├── quality_checker.py  # Stage 0 image quality & blur pre-filter
│       ├── sugarcane_validator.py# Stage 1 binary domain gating service
│       └── knowledge_base.py   # Agronomic disease advisory service
│
├── datasets/                   # Organized dataset repository by crop
│   ├── cotton/
│   │   ├── raw/                # Raw class folders (bacterial_blight, curl_virus, ...)
│   │   ├── processed/          # Stratified train/validation/test image splits
│   │   └── metadata/           # Data split CSVs, summaries, and class mappings
│   ├── soybean/
│   │   ├── raw_zips/           # Ingested raw disease ZIP archives
│   │   └── metadata/           # Data split CSVs, summaries, and class mappings
│   └── sugarcane/
│       ├── Healthy/            # Validated sugarcane class samples
│       ├── Mosaic/
│       ├── RedRot/
│       ├── Rust/
│       ├── Yellow/
│       ├── gating/             # Balanced gating OOD dataset (sugarcane vs non-sugarcane)
│       └── splits/             # 70/15/15 stratified dataset splits
│
├── training/                   # Crop-specific training & evaluation pipelines
│   ├── cotton/
│   │   ├── train.py            # Cotton training & evaluation engine
│   │   ├── dataset_prep.py     # Cotton dataset integrity and audit
│   │   └── evaluation/
│   │       └── evaluate.py     # Evaluation & metrics generation
│   ├── soybean/
│   │   ├── train.py            # Soybean training & evaluation engine
│   │   └── dataset_prep.py     # Soybean ingestion & stratified splitting
│   └── sugarcane/
│       ├── train.py            # Sugarcane disease model trainer
│       ├── train_validator.py  # MobileNetV3 gating validator trainer
│       ├── prepare_gating.py   # Gating synthetic OOD generator
│       ├── dataset.py          # SugarcaneDataset & loader utilities
│       ├── main.py             # Full pipeline training & evaluation orchestrator
│       └── evaluation/
│           └── evaluate.py     # Test set evaluator & confusion matrix generator
│
├── models/                     # Trained weights, checkpoints & ONNX binaries
│   ├── cotton/                 # Trained DenseNet121, ViT, and ONNX models
│   ├── soybean/                # Trained DenseNet121 and ViT checkpoints
│   └── sugarcane/              # Best checkpoint files (.pth)
│
├── outputs/                    # Evaluation metrics, confusion matrices, and figures
│   ├── cotton/                 # Cotton classification reports & metrics
│   ├── soybean/                # Soybean comparison charts & CSV summaries
│   └── sugarcane/              # Sugarcane training curves, metrics, and figures
│
├── scripts/                    # Convenience CLI runners and environmental verification
│   ├── train_and_evaluate_cotton.py
│   ├── train_and_evaluate_soybean.py
│   ├── extract_and_prepare_soybean.py
│   ├── verify_and_prepare_dataset.py
│   ├── finalize_cotton_evaluation.py
│   └── test_gpu_environment.py
│
├── tests/                      # Automated test suite (FastAPI, Pipeline, Integration)
├── static/                     # Web dashboard frontend (HTML, CSS, JS, Locales, Samples)
├── utils/                      # Metrics calculation and plotting utilities
├── requirements.txt            # Python runtime dependencies
├── app.py                      # Backward-compatible application root entrypoint
├── config.py                   # Backward-compatible configuration wrapper
├── inference.py                # Backward-compatible inference wrapper
├── validator.py                # Backward-compatible validator wrapper
└── README.md                   # Project documentation
```

---

## 🌾 Supported Crops & Pathologies

| Crop | Disease Classes | Model Backbone |
| :--- | :--- | :--- |
| **Sugarcane** | Healthy, Mosaic Virus, Red Rot, Rust, Yellow Leaf Disease | DenseNet121 + Transformer Encoder Hybrid (Option A) |
| **Cotton** | Bacterial Blight, Curl Virus, Fusarium Wilt, Healthy | DenseNet121 & ViT-B/16 (PyTorch + ONNX) |
| **Soybean** | Healthy, Rust, Mosaic Virus, Septoria Brown Spot, Frogeye Leaf Spot, Caterpillar/Semilooper Pest Attack | DenseNet121 & ViT-B/16 (PyTorch + AMP) |

---

## 🚀 Quickstart

### 1. Installation
Install project dependencies:
```bash
pip install -r requirements.txt
```

### 2. Launch the Web Application
Start the FastAPI server:
```bash
python app.py
```
Or via Uvicorn:
```bash
uvicorn app.api.app:app --host 127.0.0.1 --port 8000 --reload
```
Open your browser and navigate to **`http://127.0.0.1:8000/`**.

---

## 🧪 Running Tests
Execute the automated test suite with pytest:
```bash
pytest
```
Or run individual test modules:
```bash
pytest tests/test_api.py
pytest tests/test_cotton_api.py
pytest tests/test_soybean_integration.py
```

---

## 🔬 Training Pipelines

To train or evaluate specific crops:

- **Sugarcane**:
  ```bash
  python training/sugarcane/main.py --epochs 15 --batch_size 32
  ```
- **Cotton**:
  ```bash
  python training/cotton/train.py --arch DenseNet121
  ```
- **Soybean**:
  ```bash
  python training/soybean/train.py --arch DenseNet121
  ```
