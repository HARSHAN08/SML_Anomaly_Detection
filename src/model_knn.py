import numpy as np
import time
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score

class KNNAnomalyDetector:
    

    def __init__(
        self,
        k: int = 10,
        algorithm: str = "ball_tree",
        metric: str = "euclidean",
        aggregation: str = "kth",
    ):
        self.k = k
        self.algorithm = algorithm
        self.metric = metric
        self.aggregation = aggregation
        self.nn_ = None
        self.best_params_ = {}

    def fit(self, X_train: np.ndarray) -> "KNNAnomalyDetector":
        
        print(f"[kNN] Indexing {len(X_train):,} training samples "
              f"(k={self.k}, algorithm={self.algorithm}, metric={self.metric})")
        t0 = time.time()
        self.nn_ = NearestNeighbors(
            n_neighbors=self.k,
            algorithm=self.algorithm,
            metric=self.metric,
            n_jobs=-1,
        )
        self.nn_.fit(X_train)
        print(f"[kNN] Index built in {time.time()-t0:.2f}s")
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        
        if self.nn_ is None:
            raise RuntimeError("Call fit() before score().")
        distances, _ = self.nn_.kneighbors(X)

        if self.aggregation == "kth":
            return distances[:, -1]
        elif self.aggregation == "mean":
            return distances.mean(axis=1)
        elif self.aggregation == "max":
            return distances.max(axis=1)
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

    def predict(self, X: np.ndarray, threshold: float = None,
                contamination: float = 0.05) -> np.ndarray:
        
        scores = self.score(X)
        if threshold is None:
            threshold = np.quantile(scores, 1 - contamination)
        return (scores >= threshold).astype(int)

    def tune(
        self,
        X_train_normal: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        k_values: list = None,
        aggregation_values: list = None,
        verbose: bool = True,
    ) -> tuple[dict, list]:
        
        if k_values is None:
            k_values = [5, 10, 20, 50]
        if aggregation_values is None:
            aggregation_values = ["kth", "mean"]

        print(f"[kNN] Tuning: {len(k_values)} k × {len(aggregation_values)} agg "
              f"= {len(k_values)*len(aggregation_values)} combinations")

        best_score = -np.inf
        best_params = {}
        results = []

        max_k = max(k_values)
        nn_max = NearestNeighbors(
            n_neighbors=max_k, algorithm=self.algorithm,
            metric=self.metric, n_jobs=-1
        )
        nn_max.fit(X_train_normal)
        distances, _ = nn_max.kneighbors(X_val)

        for k in k_values:
            d_k = distances[:, :k]
            for agg in aggregation_values:
                if agg == "kth":
                    val_scores = d_k[:, -1]
                elif agg == "mean":
                    val_scores = d_k.mean(axis=1)
                elif agg == "max":
                    val_scores = d_k.max(axis=1)
                else:
                    continue

                pr_auc = average_precision_score(y_val, val_scores)
                results.append({"k": k, "aggregation": agg, "pr_auc": pr_auc})

                if verbose:
                    print(f"  k={k:3d}  agg={agg:4s}  PR-AUC={pr_auc:.4f}")

                if pr_auc > best_score:
                    best_score = pr_auc
                    best_params = {"k": k, "aggregation": agg, "pr_auc": pr_auc}

        self.k = best_params["k"]
        self.aggregation = best_params["aggregation"]
        self.best_params_ = best_params
        self.nn_ = None

        print(f"\n[kNN] Best params → k={self.k}, aggregation={self.aggregation}, "
              f"PR-AUC={best_score:.4f}")
        print(f"[kNN] Re-fitting with best params...")
        self.fit(X_train_normal)

        return best_params, results

    def find_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        metric: str = "f1",
    ) -> float:
        
        from sklearn.metrics import precision_recall_curve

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
        print(f"[kNN] Optimal threshold={best_threshold:.4f} "
              f"(F1={f1s[best_idx]:.4f} at precision={precision[best_idx]:.4f}, "
              f"recall={recall[best_idx]:.4f})")
        return best_threshold
