# Hyperspectral Image Classification using Hybrid 3D-CNN + SVM

> **Final Year Major Project** — Deep Learning for Remote Sensing

A hybrid deep learning model combining **3D Convolutional Neural Networks** for spatial-spectral feature extraction and **Support Vector Machines** for robust hyperspectral image classification, with an interactive Streamlit web interface.

---

## 🏗️ Architecture

```
HSI Image → Normalization → PCA Reduction → 3D Patch Extraction
    → 3D-CNN Feature Extractor (Conv3D×4 → FC → 128-dim features)
    → SVM Classifier → Classification Map
```

### Hybrid Model Design
| Component | Role | Details |
|-----------|------|---------|
| **3D-CNN** | Feature Extractor | 4 Conv3D blocks + BatchNorm + ReLU + AdaptiveAvgPool → 128-dim vector |
| **SVM** | Classifier | RBF kernel, trained on deep CNN features |

### Why Hybrid?
- **3D-CNN** captures joint spatial-spectral patterns that 2D methods miss
- **SVM** provides superior generalization with limited training samples
- Combined approach achieves **higher accuracy** than either method alone

---

## 📦 Supported Datasets

| Dataset | Size | Bands | Classes |
|---------|------|-------|---------|
| **Indian Pines** | 145×145 | 200 | 16 |
| **Pavia University** | 610×340 | 103 | 9 |
| **Salinas** | 512×217 | 204 | 16 |

Datasets are **auto-downloaded** from the University of the Basque Country (EHU) repository.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Web Interface

```bash
streamlit run app.py
```

### 3. Train from Command Line (Optional)

```bash
python -m src.train
```

---

## 📁 Project Structure

```
Major Project/
├── app.py                  # Streamlit web application (main UI)
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── src/
│   ├── __init__.py         # Package init
│   ├── dataset.py          # Dataset download & loading
│   ├── preprocessing.py    # Normalization, PCA, patch extraction
│   ├── model.py            # Hybrid 3D-CNN + SVM model
│   ├── train.py            # Training pipeline
│   ├── inference.py        # Classification of new images
│   └── visualization.py    # Plotting & visualization utilities
├── data/                   # Downloaded datasets (auto-created)
└── saved_models/           # Trained models (auto-created)
```

---

## 🖥️ Web Interface Features

### Dashboard
- Model architecture visualization
- Dataset information
- Project workflow overview

### Train Model
- Select from 3 benchmark datasets
- Configure hyperparameters (PCA components, patch size, epochs, etc.)
- Real-time training progress
- Live accuracy metrics

### Classify Image
- Upload custom .mat / .npy hyperspectral files
- One-click classification
- False color composite preview
- Classification map with legend
- Confidence heatmap
- Class distribution pie chart

### Results Analysis
- Overall Accuracy (OA), Average Accuracy (AA), Cohen's Kappa
- Interactive per-class accuracy charts
- Confusion matrix heatmap
- PCA variance analysis
- Full classification report
- GT vs prediction comparison

---

## 🔧 Hyperparameter Guide

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| PCA Components | 30 | 5-60 | Higher = more spectral info, slower training |
| Patch Size | 25 | 9-25 | Larger = more spatial context, more memory |
| CNN Epochs | 100 | 20-200 | More = better features, risk of overfitting |
| Batch Size | 64 | 16-256 | Larger = faster, needs more GPU memory |
| Learning Rate | 0.001 | 0.0001-0.01 | Lower = more stable, slower convergence |
| SVM Kernel | RBF | rbf/linear/poly | RBF works best for most HSI tasks |
| SVM C | 100 | 0.1-1000 | Higher = tighter fit, risk of overfitting |

---

## 📊 Expected Performance

| Dataset | OA (%) | AA (%) | Kappa |
|---------|--------|--------|-------|
| Indian Pines | 95-99 | 93-98 | 0.94-0.99 |
| Pavia University | 97-99 | 96-99 | 0.96-0.99 |
| Salinas | 97-99 | 97-99 | 0.97-0.99 |

*Results vary with hyperparameters and train/test split.*

---

## 🛠️ Technology Stack

- **PyTorch** — Deep learning framework (3D-CNN)
- **scikit-learn** — SVM classifier & preprocessing
- **Streamlit** — Interactive web interface
- **Plotly** — Interactive visualizations
- **Matplotlib / Seaborn** — Static plots
- **SciPy** — .mat file handling
- **NumPy** — Numerical computing

---

## 📝 References

1. Li, Y., Zhang, H., & Shen, Q. (2017). Spectral-Spatial Classification of Hyperspectral Imagery with 3D Convolutional Neural Network. *Remote Sensing*.
2. Melgani, F., & Bruzzone, L. (2004). Classification of Hyperspectral Remote Sensing Images with Support Vector Machines. *IEEE TGRS*.
3. Chen, Y., Jiang, H., Li, C., Jia, X., & Ghamisi, P. (2016). Deep Feature Extraction and Classification of Hyperspectral Images Based on Convolutional Neural Networks. *IEEE TGRS*.

---

*Built for Final Year Major Project Presentation*
