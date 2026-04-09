import numpy as np
import time
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import average_precision_score


class IsolationForestDetector:

    def __init__(self, n_estimators=100, max_samples="auto",
                 contamination=0.001, random_state=42):
        self.n_estimators  = n_estimators
        self.max_samples   = max_samples
        self.contamination = contamination
        self.random_state  = random_state
        self.model         = None
        self.best_params_  = {}

    def fit(self, X_train):
        print(f"[IForest] Fitting on {len(X_train):,} samples "
              f"(n_estimators={self.n_estimators}, contamination={self.contamination})")
        t0 = time.time()
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model.fit(X_train)
        print(f"[IForest] Fit complete in {time.time()-t0:.1f}s")
        return self

    def score(self, X):
        if self.model is None:
            raise RuntimeError("Call fit() before score().")
        return -self.model.score_samples(X)

    def predict(self, X, threshold=None, contamination=0.001):
        scores = self.score(X)
        if threshold is None:
            threshold = np.quantile(scores, 1 - contamination)
        return (scores >= threshold).astype(int)

    def tune(self, X_train, X_val, y_val,
             n_estimators_values=None, contamination_values=None, verbose=True):
        if n_estimators_values is None:
            n_estimators_values = [50, 100, 200]
        if contamination_values is None:
            contamination_values = [0.001, 0.005, 0.01]

        print(f"[IForest] Tuning: {len(n_estimators_values)} n_est × "
              f"{len(contamination_values)} contam = "
              f"{len(n_estimators_values)*len(contamination_values)} combinations")

        best_score  = -np.inf
        best_params = {}
        results     = []

        for n_est in n_estimators_values:
            for contam in contamination_values:
                mdl = IsolationForest(n_estimators=n_est, contamination=contam,
                                      random_state=self.random_state, n_jobs=-1)
                mdl.fit(X_train)
                val_scores = -mdl.score_samples(X_val)
                pr_auc = average_precision_score(y_val, val_scores)
                results.append({"n_estimators": n_est, "contamination": contam, "pr_auc": pr_auc})
                if verbose:
                    print(f"  n_est={n_est:3d}  contam={contam:.4f}  PR-AUC={pr_auc:.4f}")
                if pr_auc > best_score:
                    best_score  = pr_auc
                    best_params = {"n_estimators": n_est, "contamination": contam, "pr_auc": pr_auc}
                    self.model  = mdl

        self.n_estimators  = best_params["n_estimators"]
        self.contamination = best_params["contamination"]
        self.best_params_  = best_params
        print(f"\n[IForest] Best → n_estimators={self.n_estimators}, "
              f"contamination={self.contamination}, PR-AUC={best_score:.4f}")
        return best_params, results

    def find_threshold(self, X_val, y_val, metric="f1"):
        from sklearn.metrics import precision_recall_curve
        scores = self.score(X_val)
        precision, recall, thresholds = precision_recall_curve(y_val, scores)
        f1s = np.where(
            (precision[:-1] + recall[:-1]) > 0,
            2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]), 0)
        best_idx  = np.argmax(f1s) if metric == "f1" else np.argmax(precision[:-1])
        thr = thresholds[best_idx]
        print(f"[IForest] Optimal threshold={thr:.4f} "
              f"(F1={f1s[best_idx]:.4f}, P={precision[best_idx]:.4f}, R={recall[best_idx]:.4f})")
        return thr


class LOFDetector:

    def __init__(self, n_neighbors=20, metric="euclidean", contamination=0.001):
        self.n_neighbors   = n_neighbors
        self.metric        = metric
        self.contamination = contamination
        self.model         = None
        self.best_params_  = {}

    def fit(self, X_train):
        print(f"[LOF] Fitting on {len(X_train):,} samples "
              f"(n_neighbors={self.n_neighbors}, metric={self.metric})")
        t0 = time.time()
        self.model = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            metric=self.metric,
            contamination=self.contamination,
            novelty=True,
            n_jobs=-1,
        )
        self.model.fit(X_train)
        print(f"[LOF] Fit complete in {time.time()-t0:.2f}s")
        return self

    def score(self, X):
        if self.model is None:
            raise RuntimeError("Call fit() before score().")
        return -self.model.score_samples(X)

    def predict(self, X, threshold=None, contamination=0.001):
        scores = self.score(X)
        if threshold is None:
            threshold = np.quantile(scores, 1 - contamination)
        return (scores >= threshold).astype(int)

    def tune(self, X_train, X_val, y_val,
             k_values=None, verbose=True):
        if k_values is None:
            k_values = [10, 20, 50]

        print(f"[LOF] Tuning over {len(k_values)} k values")
        best_score  = -np.inf
        best_params = {}
        results     = []

        for k in k_values:
            mdl = LocalOutlierFactor(n_neighbors=k, metric=self.metric,
                                     contamination=self.contamination,
                                     novelty=True, n_jobs=-1)
            mdl.fit(X_train)
            val_scores = -mdl.score_samples(X_val)
            pr_auc = average_precision_score(y_val, val_scores)
            results.append({"n_neighbors": k, "pr_auc": pr_auc})
            if verbose:
                print(f"  k={k:3d}  PR-AUC={pr_auc:.4f}")
            if pr_auc > best_score:
                best_score  = pr_auc
                best_params = {"n_neighbors": k, "pr_auc": pr_auc}
                self.model  = mdl

        self.n_neighbors  = best_params["n_neighbors"]
        self.best_params_ = best_params
        print(f"\n[LOF] Best → n_neighbors={self.n_neighbors}, PR-AUC={best_score:.4f}")
        return best_params, results

    def find_threshold(self, X_val, y_val, metric="f1"):
        from sklearn.metrics import precision_recall_curve
        scores = self.score(X_val)
        precision, recall, thresholds = precision_recall_curve(y_val, scores)
        f1s = np.where(
            (precision[:-1] + recall[:-1]) > 0,
            2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]), 0)
        best_idx = np.argmax(f1s) if metric == "f1" else np.argmax(precision[:-1])
        thr = thresholds[best_idx]
        print(f"[LOF] Optimal threshold={thr:.4f} "
              f"(F1={f1s[best_idx]:.4f}, P={precision[best_idx]:.4f}, R={recall[best_idx]:.4f})")
        return thr
