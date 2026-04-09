# CSE575 — Anomaly Detection Project
---

## Project structure

```
cse575_anomaly_detection/
│
├── data/
│   ├── raw/
│   │   ├── DOWNLOAD_INSTRUCTIONS.txt   ← start here
│   │   ├── creditcard.csv              ← place Kaggle download here
│   │   └── unsw/                       ← optional UNSW-NB15 files
│   └── processed/                      ← auto-generated after pipeline run
│
├── src/
│   ├── data_preprocessing.py           ← load, clean, scale, split
│   ├── model_ocsvm.py                  ← One-Class SVM
│   ├── model_knn.py                    ← kNN distance baseline
│   ├── model_iforest_lof.py            ← Isolation Forest + LOF
│   ├── model_autoencoder.py            ← Autoencoder (PyTorch / PCA fallback)
│   ├── evaluation.py                   ← shared evaluation pipeline
│   ├── run_pipeline.py                 ← CLI end-to-end runner
│   └── demo_synthetic.py               ← test without real dataset
│
├── ui/
│   ├── app.py                          ← Flask backend
│   └── index.html                      ← dashboard UI
│
├── results/
│   ├── plots/                          ← curves.png, confusion_matrices.png
│   ├── scores/                         ← model score .npy files
│   └── tables/                         ← comparison_table.csv
└── README.md
```

---

## Quick start

### 1. Install dependencies
```bash
pip install flask numpy pandas scikit-learn matplotlib
pip install torch  # optional — for full Autoencoder (falls back to PCA if missing)
```

### 2. Get the dataset
```
See data/raw/DOWNLOAD_INSTRUCTIONS.txt
→ https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
→ Place creditcard.csv in data/raw/
```

### 3a. Launch the UI (recommended)
```bash
cd cse575_anomaly_detection
python ui/app.py
# Open http://localhost:5000
```

### 3b. OR run from the command line
```bash
# With real dataset:
python src/run_pipeline.py --dataset creditcard --data_path data/raw/creditcard.csv

# With synthetic data (no download needed):
python src/demo_synthetic.py
```

---

## Dataset

| Dataset | Rows | Anomaly rate | Features | Download |
|---------|------|-------------|---------|---------|
| Credit Card Fraud (ULB) | 284,807 | 0.17% | 30 | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| UNSW-NB15 | 2.54M | ~14% | 49 | [Kaggle mirror](https://www.kaggle.com/datasets/dhoogla/unswnb15) |
| NSL-KDD | 125k train | ~46% | 41 | [UNB](https://www.unb.ca/cic/datasets/nsl.html) |

Primary dataset: **Credit Card Fraud (ULB)** — already PCA-transformed, most extreme imbalance, strongest fit for the proposal.

---

## Models implemented

### One-Class SVM (`src/model_ocsvm.py`)
- Trained on normal data only
- RBF kernel with tunable `nu` (contamination) and `gamma`
- Anomaly score = `-decision_function(X)` (higher = more anomalous)
- Threshold selected by F1-maximization on validation set

### kNN Distance Baseline (`src/model_knn.py`)
- Anomaly score = distance to k-th nearest neighbor
- Supports `kth`, `mean`, `max` aggregation strategies
- Uses `ball_tree` index for speed on high-dimensional data

### Isolation Forest (`src/model_iforest_lof.py`)
- Trained on full training set (normal + anomaly)
- Isolates anomalies by random partitioning — anomalies are isolated in fewer splits
- Tunable `n_estimators` and `contamination`
- Anomaly score = `-score_samples(X)` (higher = more anomalous)

### Local Outlier Factor (`src/model_iforest_lof.py`)
- Trained on normal data only (`novelty=True` for test-time scoring)
- Compares local density of each point to its neighbors — low relative density = anomaly
- Tunable `n_neighbors`
- Best overall PR-AUC on the credit card dataset

### Autoencoder (`src/model_autoencoder.py`)
- Trained on normal data only — learns to reconstruct normal patterns
- Anomaly score = mean squared reconstruction error (higher = more anomalous)
- PyTorch implementation with encoder → bottleneck → decoder, batch norm, early stopping
- Falls back to PCA-based reconstruction if PyTorch is not installed

---

## Evaluation metrics

| Metric | Why |
|--------|-----|
| **PR-AUC** | Primary. Handles extreme imbalance; random baseline = anomaly rate |
| **ROC-AUC** | Secondary. Good for ranking comparison across models |
| **F1** | Threshold-dependent; reported at optimal validation threshold |
| Precision / Recall | Application trade-off (false alarms vs missed fraud) |

---

## Results summary (Credit Card Fraud dataset)

| Model | ROC-AUC | PR-AUC | F1 |
|-------|---------|--------|----|
| One-Class SVM | 0.9490 | 0.1090 | 0.2532 |
| kNN baseline | 0.9509 | 0.1185 | 0.2667 |
| Isolation Forest | 0.9547 | 0.0357 | 0.0769 |
| LOF | 0.9158 | 0.2484 | 0.3761 |
| Autoencoder | 0.9496 | 0.0634 | 0.1420 |

All models achieve ROC-AUC > 0.91. LOF achieves the best PR-AUC and F1 under extreme class imbalance (0.132% anomaly rate).