import numpy as np
import time
from sklearn.svm import OneClassSVM
from sklearn.metrics import average_precision_score
from itertools import product

class OneClassSVMDetector:
    

    def __init__(self, kernel: str = "rbf", nu: float = 0.05,
                 gamma: str = "scale", random_state: int = 42):
        self.kernel = kernel
        self.nu = nu
        self.gamma = gamma
        self.random_state = random_state
        self.model = None
        self.best_params_ = {}

    def fit(self, X_train_normal: np.ndarray) -> "OneClassSVMDetector":
        
        print(f"[OCSVM] Fitting on {len(X_train_normal):,} normal samples "
              f"(kernel={self.kernel}, nu={self.nu}, gamma={self.gamma})")
        t0 = time.time()
        self.model = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma)
        self.model.fit(X_train_normal)
        print(f"[OCSVM] Fit complete in {time.time()-t0:.1f}s")
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        
        if self.model is None:
            raise RuntimeError("Call fit() before score().")
        return -self.model.decision_function(X)

    def predict(self, X: np.ndarray, threshold: float = None) -> np.ndarray:
        
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        if threshold is None:
            raw = self.model.predict(X)
            return (raw == -1).astype(int)
        else:
            return (self.score(X) >= threshold).astype(int)

    def tune(
        self,
        X_train_normal: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        nu_values: list = None,
        gamma_values: list = None,
        verbose: bool = True,
    ) -> dict:
        
        if nu_values is None:
            nu_values = [0.01, 0.05, 0.1, 0.2]
        if gamma_values is None:
            gamma_values = ["scale", "auto", 0.001, 0.01, 0.1]

        print(f"[OCSVM] Tuning: {len(nu_values)} nu × {len(gamma_values)} gamma "
              f"= {len(nu_values)*len(gamma_values)} combinations")

        best_score = -np.inf
        best_params = {}
        results = []

        for nu, gamma in product(nu_values, gamma_values):
            try:
                mdl = OneClassSVM(kernel=self.kernel, nu=nu, gamma=gamma)
                mdl.fit(X_train_normal)
                val_scores = -mdl.decision_function(X_val)
                pr_auc = average_precision_score(y_val, val_scores)
                results.append({"nu": nu, "gamma": gamma, "pr_auc": pr_auc})

                if verbose:
                    print(f"  nu={nu:.3f}  gamma={str(gamma):8s}  PR-AUC={pr_auc:.4f}")

                if pr_auc > best_score:
                    best_score = pr_auc
                    best_params = {"nu": nu, "gamma": gamma, "pr_auc": pr_auc}
                    self.model = mdl

            except Exception as e:
                print(f"  [warn] nu={nu}, gamma={gamma} failed: {e}")

        self.nu = best_params["nu"]
        self.gamma = best_params["gamma"]
        self.best_params_ = best_params

        print(f"\n[OCSVM] Best params → nu={self.nu}, gamma={self.gamma}, "
              f"PR-AUC={best_score:.4f}")
        return best_params, results

    def find_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        metric: str = "f1",
    ) -> float:
        
        from sklearn.metrics import precision_recall_curve, f1_score

        scores = self.score(X_val)
        precision, recall, thresholds = precision_recall_curve(y_val, scores)

        f1s = np.where(
            (precision[:-1] + recall[:-1]) > 0,
            2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]),
            0
        )

        if metric == "f1":
            best_idx = np.argmax(f1s)
        elif metric == "precision":
            best_idx = np.argmax(precision[:-1])
        elif metric == "recall":
            best_idx = np.argmax(recall[:-1])
        else:
            raise ValueError(f"Unknown metric: {metric}")

        best_threshold = thresholds[best_idx]
        print(f"[OCSVM] Optimal threshold={best_threshold:.4f} "
              f"(F1={f1s[best_idx]:.4f} at precision={precision[best_idx]:.4f}, "
              f"recall={recall[best_idx]:.4f})")
        return best_threshold
