import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
import os

def evaluate_model(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    model_name: str = "Model",
    verbose: bool = True,
) -> dict:
    
    y_pred = (scores >= threshold).astype(int)

    prec  = precision_score(y_true, y_pred, zero_division=0)
    rec   = recall_score(y_true, y_pred, zero_division=0)
    f1    = f1_score(y_true, y_pred, zero_division=0)
    roc   = roc_auc_score(y_true, scores)
    pr    = average_precision_score(y_true, scores)
    cm    = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "model":         model_name,
        "threshold":     threshold,
        "precision":     prec,
        "recall":        rec,
        "f1":            f1,
        "roc_auc":       roc,
        "pr_auc":        pr,
        "tp":            int(tp),
        "fp":            int(fp),
        "tn":            int(tn),
        "fn":            int(fn),
        "scores":        scores,
    }

    if verbose:
        print(f"\n{'─'*50}")
        print(f"  {model_name}")
        print(f"{'─'*50}")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1-Score  : {f1:.4f}")
        print(f"  ROC-AUC   : {roc:.4f}")
        print(f"  PR-AUC    : {pr:.4f}")
        print(f"  Threshold : {threshold:.4f}")
        print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        print(f"{'─'*50}")

    return metrics

class Evaluator:
    

    COLORS = ["#534AB7", "#1D9E75", "#D85A30", "#BA7517", "#185FA5", "#993556"]

    def __init__(self, y_true: np.ndarray):
        self.y_true = y_true
        self.results = []

    def add_model(
        self,
        name: str,
        scores: np.ndarray,
        threshold: float,
        verbose: bool = True,
    ) -> dict:
        
        metrics = evaluate_model(self.y_true, scores, threshold, name, verbose)
        self.results.append(metrics)
        return metrics

    def print_summary(self):
        
        if not self.results:
            print("No models added yet.")
            return

        print(f"\n{'='*72}")
        print(f"  MODEL COMPARISON SUMMARY")
        print(f"{'='*72}")
        header = f"  {'Model':<22} {'Prec':>6} {'Recall':>6} {'F1':>6} {'ROC-AUC':>8} {'PR-AUC':>8}"
        print(header)
        print(f"  {'-'*65}")
        for r in self.results:
            print(f"  {r['model']:<22} {r['precision']:>6.4f} {r['recall']:>6.4f} "
                  f"{r['f1']:>6.4f} {r['roc_auc']:>8.4f} {r['pr_auc']:>8.4f}")
        print(f"{'='*72}")

        metrics_to_check = ["f1", "pr_auc", "roc_auc"]
        print("\n  Best model per metric:")
        for m in metrics_to_check:
            best = max(self.results, key=lambda x: x[m])
            print(f"    {m:10s} → {best['model']} ({best[m]:.4f})")

    def plot_curves(
        self,
        save_path: str = "results/curves.png",
        figsize: tuple = (14, 6),
        dpi: int = 150,
    ):
        
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

        fig = plt.figure(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#FAFAFA")
        gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.32)

        ax_roc = fig.add_subplot(gs[0])
        ax_pr  = fig.add_subplot(gs[1])

        for i, r in enumerate(self.results):
            color = self.COLORS[i % len(self.COLORS)]
            scores = r["scores"]

            fpr, tpr, _ = roc_curve(self.y_true, scores)
            ax_roc.plot(fpr, tpr, color=color, lw=1.8,
                        label=f"{r['model']} (AUC={r['roc_auc']:.3f})")

            prec, rec, _ = precision_recall_curve(self.y_true, scores)
            ax_pr.plot(rec, prec, color=color, lw=1.8,
                       label=f"{r['model']} (AP={r['pr_auc']:.3f})")

        ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5, label="Random")
        ax_roc.set_xlim([0, 1])
        ax_roc.set_ylim([0, 1.02])
        ax_roc.set_xlabel("False Positive Rate", fontsize=11)
        ax_roc.set_ylabel("True Positive Rate", fontsize=11)
        ax_roc.set_title("ROC Curves", fontsize=12, fontweight="bold")
        ax_roc.legend(fontsize=8, loc="lower right")
        ax_roc.grid(True, alpha=0.25)
        ax_roc.set_facecolor("#F8F8F8")

        baseline = self.y_true.mean()
        ax_pr.axhline(y=baseline, color="k", linestyle="--", lw=0.8,
                      alpha=0.5, label=f"Random (AP={baseline:.3f})")
        ax_pr.set_xlim([0, 1])
        ax_pr.set_ylim([0, 1.02])
        ax_pr.set_xlabel("Recall", fontsize=11)
        ax_pr.set_ylabel("Precision", fontsize=11)
        ax_pr.set_title("Precision–Recall Curves", fontsize=12, fontweight="bold")
        ax_pr.legend(fontsize=8, loc="upper right")
        ax_pr.grid(True, alpha=0.25)
        ax_pr.set_facecolor("#F8F8F8")

        fig.suptitle("Anomaly Detection — Model Comparison", fontsize=13,
                     fontweight="bold", y=1.01)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)
        print(f"[eval] Curves saved to {save_path}")

    def plot_confusion_matrices(
        self,
        save_path: str = "results/confusion_matrices.png",
        dpi: int = 150,
    ):
        
        n = len(self.results)
        if n == 0:
            print("No models added yet.")
            return

        fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), dpi=dpi)
        fig.patch.set_facecolor("#FAFAFA")
        if n == 1:
            axes = [axes]

        for ax, r in zip(axes, self.results):
            cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
            im = ax.imshow(cm, cmap="Blues", aspect="auto")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Normal", "Pred Anomaly"], fontsize=9)
            ax.set_yticklabels(["True Normal", "True Anomaly"], fontsize=9)
            ax.set_title(r["model"], fontsize=10, fontweight="bold")
            for row in range(2):
                for col in range(2):
                    ax.text(col, row, f"{cm[row, col]:,}", ha="center", va="center",
                            fontsize=11, color="white" if cm[row, col] > cm.max() * 0.5 else "black")

        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)
        print(f"[eval] Confusion matrices saved to {save_path}")

    def export_table(self, save_path: str = "results/comparison_table.csv") -> pd.DataFrame:
        
        rows = []
        for r in self.results:
            rows.append({
                "Model":      r["model"],
                "Precision":  round(r["precision"], 4),
                "Recall":     round(r["recall"], 4),
                "F1-Score":   round(r["f1"], 4),
                "ROC-AUC":   round(r["roc_auc"], 4),
                "PR-AUC":    round(r["pr_auc"], 4),
                "TP":        r["tp"],
                "FP":        r["fp"],
                "FN":        r["fn"],
                "TN":        r["tn"],
                "Threshold": round(r["threshold"], 4),
            })
        df = pd.DataFrame(rows)
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"[eval] Table saved to {save_path}")
        return df

def make_val_split(X_test, y_test, val_fraction=0.3, random_state=42):
    
    from sklearn.model_selection import train_test_split
    X_val, X_final, y_val, y_final = train_test_split(
        X_test, y_test, test_size=(1 - val_fraction),
        random_state=random_state, stratify=y_test
    )
    print(f"[eval] Val: {len(X_val):,} | Final test: {len(X_final):,} | "
          f"Anomaly rate in val: {y_val.mean()*100:.2f}%")
    return X_val, X_final, y_val, y_final
