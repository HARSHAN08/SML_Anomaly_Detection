# SML_Project — Anomaly Detection: Detecting Rare and Unusual Patterns Using ML

## Overview

This project implements anomaly detection techniques using statistical and machine learning methods to identify rare and unusual patterns in data. It covers classical approaches (Isolation Forest, LOF, One-Class SVM) as well as deep learning methods (Autoencoders, VAEs).

## Folder Structure

```
SML_Project/
├── README.md
├── requirements.txt
├── setup.py
├── data/
│   ├── raw/                  # Original, unprocessed datasets
│   └── processed/            # Cleaned and feature-engineered data
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis
│   ├── 02_preprocessing.ipynb# Data cleaning and feature engineering
│   ├── 03_modeling.ipynb     # Model training and evaluation
│   └── 04_results.ipynb      # Results visualization and comparison
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py      # Data loading utilities
│   │   └── preprocess.py     # Preprocessing and feature engineering
│   ├── models/
│   │   ├── __init__.py
│   │   ├── isolation_forest.py
│   │   ├── local_outlier_factor.py
│   │   ├── one_class_svm.py
│   │   └── autoencoder.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py        # Precision, recall, F1, AUC-ROC
│   └── utils/
│       ├── __init__.py
│       └── visualization.py  # Plotting and visualization helpers
├── configs/
│   └── config.yaml           # Hyperparameters and experiment settings
├── results/
│   ├── figures/              # Saved plots and charts
│   └── logs/                 # Training logs and experiment results
└── tests/
    ├── __init__.py
    ├── test_preprocess.py
    └── test_models.py
```

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/<your-username>/SML_Project.git
cd SML_Project
pip install -r requirements.txt
```

### Usage

1. Place your dataset in `data/raw/`.
2. Run the notebooks in order (`01_eda` → `02_preprocessing` → `03_modeling` → `04_results`).
3. Or use the source modules directly:

```python
from src.data.preprocess import preprocess_data
from src.models.isolation_forest import train_isolation_forest
from src.evaluation.metrics import evaluate_model
```

## Models

| Model                  | Type              |
|------------------------|-------------------|
| Isolation Forest       | Tree-based        |
| Local Outlier Factor   | Density-based     |
| One-Class SVM          | Boundary-based    |
| Autoencoder            | Deep Learning     |

## Evaluation Metrics

- Precision / Recall / F1-Score
- AUC-ROC Curve
- Confusion Matrix

