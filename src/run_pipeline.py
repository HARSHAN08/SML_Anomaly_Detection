import argparse
import os
import numpy as np

from data_preprocessing import load_and_preprocess
from model_ocsvm import OneClassSVMDetector
from model_knn import KNNAnomalyDetector
from model_iforest_lof import IsolationForestDetector, LOFDetector
from model_autoencoder import AutoencoderDetector
from evaluation import Evaluator, make_val_split


def parse_args():
    p = argparse.ArgumentParser(description="CSE575 Anomaly Detection Pipeline")
    p.add_argument("--dataset",       default="creditcard", choices=["creditcard", "nslkdd"])
    p.add_argument("--data_path",     default="creditcard.csv")
    p.add_argument("--nsl_test_path", default=None)
    p.add_argument("--no_tune",       action="store_true")
    p.add_argument("--max_normal",    type=int, default=50_000)
    p.add_argument("--results_dir",   default="results")
    p.add_argument("--random_state",  type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    print("\n" + "═"*60)
    print("  STEP 1: Data loading and preprocessing")
    print("═"*60)

    X_train, X_test, y_train, y_test, X_train_normal, scaler, feature_names = \
        load_and_preprocess(
            path=args.data_path,
            dataset=args.dataset,
            max_train_normal=args.max_normal,
            nsl_test_path=args.nsl_test_path,
            random_state=args.random_state,
        )
    X_val, X_final, y_val, y_final = make_val_split(X_test, y_test, val_fraction=0.3)

    print("\n" + "═"*60)
    print("  STEP 2: One-Class SVM")
    print("═"*60)
    svm = OneClassSVMDetector()
    if not args.no_tune:
        svm.tune(X_train_normal, X_val, y_val,
                 nu_values=[0.01, 0.05, 0.1], gamma_values=["scale", "auto", 0.01])
    else:
        svm.fit(X_train_normal)
    svm_thr    = svm.find_threshold(X_val, y_val)
    svm_scores = svm.score(X_final)
    np.save(os.path.join(args.results_dir, "svm_scores.npy"), svm_scores)

    print("\n" + "═"*60)
    print("  STEP 3: kNN Baseline")
    print("═"*60)
    knn = KNNAnomalyDetector()
    if not args.no_tune:
        knn.tune(X_train_normal, X_val, y_val,
                 k_values=[5, 10, 20, 50], aggregation_values=["kth", "mean"])
    else:
        knn.fit(X_train_normal)
    knn_thr    = knn.find_threshold(X_val, y_val)
    knn_scores = knn.score(X_final)
    np.save(os.path.join(args.results_dir, "knn_scores.npy"), knn_scores)

    print("\n" + "═"*60)
    print("  STEP 4: Isolation Forest")
    print("═"*60)
    iforest = IsolationForestDetector(random_state=args.random_state)
    if not args.no_tune:
        iforest.tune(X_train, X_val, y_val,
                     n_estimators_values=[50, 100, 200],
                     contamination_values=[0.001, 0.005, 0.01])
    else:
        iforest.fit(X_train)
    if_thr    = iforest.find_threshold(X_val, y_val)
    if_scores = iforest.score(X_final)
    np.save(os.path.join(args.results_dir, "iforest_scores.npy"), if_scores)

    print("\n" + "═"*60)
    print("  STEP 5: Local Outlier Factor")
    print("═"*60)
    lof = LOFDetector()
    if not args.no_tune:
        lof.tune(X_train_normal, X_val, y_val, k_values=[10, 20, 50])
    else:
        lof.fit(X_train_normal)
    lof_thr    = lof.find_threshold(X_val, y_val)
    lof_scores = lof.score(X_final)
    np.save(os.path.join(args.results_dir, "lof_scores.npy"), lof_scores)

    print("\n" + "═"*60)
    print("  STEP 6: Autoencoder")
    print("═"*60)
    ae = AutoencoderDetector(epochs=50, patience=5, random_state=args.random_state)
    ae.fit(X_train_normal)
    ae_thr    = ae.find_threshold(X_val, y_val)
    ae_scores = ae.score(X_final)
    np.save(os.path.join(args.results_dir, "ae_scores.npy"), ae_scores)

    np.save(os.path.join(args.results_dir, "y_test_final.npy"), y_final)

    print("\n" + "═"*60)
    print("  STEP 7: Evaluation")
    print("═"*60)
    ev = Evaluator(y_final)
    ev.add_model("One-Class SVM",     svm_scores, threshold=svm_thr)
    ev.add_model("kNN baseline",      knn_scores, threshold=knn_thr)
    ev.add_model("Isolation Forest",  if_scores,  threshold=if_thr)
    ev.add_model("LOF",               lof_scores, threshold=lof_thr)
    ev.add_model("Autoencoder",       ae_scores,  threshold=ae_thr)

    ev.print_summary()
    ev.plot_curves(save_path=os.path.join(args.results_dir, "curves.png"))
    ev.plot_confusion_matrices(save_path=os.path.join(args.results_dir, "confusion_matrices.png"))
    ev.export_table(save_path=os.path.join(args.results_dir, "comparison_table.csv"))

    print("\n" + "═"*60)
    print(f"  Done. All outputs in: {args.results_dir}/")
    print("═"*60)
    return ev


if __name__ == "__main__":
    main()
