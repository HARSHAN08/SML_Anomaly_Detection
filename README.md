# CSE575 — Anomaly Detection Project
## Harshan Karadaguru Anjaneyareddy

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
│   ├── model_ocsvm.py                  ← One-Class SVM (Harshan)
│   ├── model_knn.py                    ← kNN distance baseline (Harshan)
│   ├── evaluation.py                   ← shared evaluation pipeline
│   ├── run_pipeline.py                 ← CLI end-to-end runner
│   └── demo_synthetic.py               ← test without real dataset
│
├── ui/
│   ├── app.py                          ← Flask backend
│   └── templates/index.html            ← dashboard UI
│
├── results/
│   ├── plots/                          ← curves.png, confusion_matrices.png
│   ├── scores/                         ← svm_scores.npy, knn_scores.npy
│   └── tables/                         ← comparison_table.csv
│
├── notebooks/                          ← place Jupyter notebooks here
└── README.md
```

---

## Quick start

### 1. Install dependencies
```bash
pip install flask numpy pandas scikit-learn matplotlib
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

## Sharing outputs with team

After running the pipeline:

| File | Share with | Purpose |
|------|-----------|---------|
| `results/scores/svm_scores.npy` | Venkat | OC-SVM scores for unified eval |
| `results/scores/knn_scores.npy` | Venkat | kNN scores for unified eval |
| `results/scores/y_final.npy` | Venkat | Ground truth labels |
| `results/tables/comparison_table.csv` | Vyshanth | Metrics for report |
| `results/plots/curves.png` | Veda Sai | ROC + PR curve plots |

---

## Models implemented (Harshan's scope)

### One-Class SVM (`src/model_ocsvm.py`)
- Trained on normal data only
- RBF kernel with tunable `nu` (contamination) and `gamma`
- Anomaly score = `-decision_function(X)` (higher = more anomalous)
- Threshold selected by F1-maximization on validation set

### kNN Distance Baseline (`src/model_knn.py`)
- Anomaly score = distance to k-th nearest neighbor
- Supports `kth`, `mean`, `max` aggregation strategies
- Uses `ball_tree` index for speed on high-dimensional data

---

## Evaluation metrics

| Metric | Why |
|--------|-----|
| **PR-AUC** | Primary. Handles extreme imbalance; random baseline = anomaly rate |
| **ROC-AUC** | Secondary. Good for ranking comparison across models |
| **F1** | Threshold-dependent; reported at optimal validation threshold |
| Precision / Recall | Application trade-off (false alarms vs missed fraud) |

---

## Integrating team-mates' models

In `src/run_pipeline.py`, find the section marked `── Placeholder hooks for team-mates ──`
and uncomment the relevant blocks when Mohamed and Rameez share their code/scores.
