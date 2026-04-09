import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model_ocsvm import OneClassSVMDetector
from model_knn import KNNAnomalyDetector
from evaluation import Evaluator, make_val_split

def make_imbalanced_dataset(n_samples=10_000, anomaly_rate=0.02, n_features=30, random_state=42):
    
    rng = np.random.default_rng(random_state)

    n_normal = int(n_samples * (1 - anomaly_rate))
    n_anomaly = n_samples - n_normal

    X_normal = rng.normal(loc=0, scale=1, size=(n_normal, n_features))
    X_anomaly = rng.normal(loc=2.5, scale=1.5, size=(n_anomaly, n_features))

    X = np.vstack([X_normal, X_anomaly])
    y = np.array([0] * n_normal + [1] * n_anomaly)

    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    print(f"[demo] Synthetic dataset: {n_samples:,} samples, "
          f"{n_anomaly} anomalies ({anomaly_rate*100:.1f}%)")
    return X, y

def main():
    print("=" * 60)
    print("  CSE575 Anomaly Detection — Synthetic Demo")
    print("=" * 60)

    X, y = make_imbalanced_dataset(n_samples=10_000, anomaly_rate=0.02)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    X_train_normal = X_train[y_train == 0]
    print(f"[demo] Train: {len(X_train):,} | Normal only: {len(X_train_normal):,} | "
          f"Test: {len(X_test):,}")

    X_val, X_final, y_val, y_final = make_val_split(X_test, y_test, val_fraction=0.3)

    print("\n" + "─" * 40)
    print("  One-Class SVM")
    print("─" * 40)
    svm = OneClassSVMDetector(nu=0.02, gamma="scale")
    svm.fit(X_train_normal)
    svm_threshold = svm.find_threshold(X_val, y_val, metric="f1")
    svm_scores = svm.score(X_final)

    print("\n" + "─" * 40)
    print("  kNN Distance Baseline")
    print("─" * 40)
    knn = KNNAnomalyDetector(k=10, aggregation="kth")
    knn.fit(X_train_normal)
    knn_threshold = knn.find_threshold(X_val, y_val, metric="f1")
    knn_scores = knn.score(X_final)

    print("\n" + "─" * 40)
    print("  Evaluation")
    print("─" * 40)
    ev = Evaluator(y_final)
    ev.add_model("One-Class SVM", svm_scores, threshold=svm_threshold)
    ev.add_model("kNN baseline",  knn_scores, threshold=knn_threshold)
    ev.print_summary()

    import os
    os.makedirs("results", exist_ok=True)
    ev.plot_curves("results/demo_curves.png")
    ev.plot_confusion_matrices("results/demo_confusion.png")
    ev.export_table("results/demo_table.csv")

    print("\n[demo] All outputs written to results/")
    print("[demo] If PR-AUC > 0.5, the models are working correctly on this dataset.")

if __name__ == "__main__":
    main()
