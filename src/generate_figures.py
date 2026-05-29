import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
import os, warnings
warnings.filterwarnings("ignore")

_HERE     = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.abspath(os.path.join(_HERE, '..', 'results', 'plots'))
SCORES_DIR= os.path.abspath(os.path.join(_HERE, '..', 'results', 'scores'))
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 55)
print("  Generating figures from YOUR actual pipeline results")
print("=" * 55)

def load_scores():
    required = ['svm_scores.npy','knn_scores.npy','iforest_scores.npy',
                'lof_scores.npy','ae_scores.npy','y_final.npy']
    missing = [f for f in required if not os.path.exists(os.path.join(SCORES_DIR, f))]
    if missing:
        print(f"\n  ERROR: Run the pipeline first (python ui/app.py or src/run_pipeline.py)")
        print(f"  Missing files: {missing}")
        return None
    return {
        'svm':  np.load(os.path.join(SCORES_DIR,'svm_scores.npy')),
        'knn':  np.load(os.path.join(SCORES_DIR,'knn_scores.npy')),
        'if':   np.load(os.path.join(SCORES_DIR,'iforest_scores.npy')),
        'lof':  np.load(os.path.join(SCORES_DIR,'lof_scores.npy')),
        'ae':   np.load(os.path.join(SCORES_DIR,'ae_scores.npy')),
        'y':    np.load(os.path.join(SCORES_DIR,'y_final.npy')),
    }

data = load_scores()
if data is None:
    exit(1)

svm_sc, knn_sc, if_sc, lof_sc, ae_sc = data['svm'], data['knn'], data['if'], data['lof'], data['ae']
y = data['y'].astype(int)

MODEL_NAMES   = ["One-Class SVM", "kNN baseline", "Isolation Forest", "LOF", "Autoencoder"]
MODEL_SCORES  = [svm_sc, knn_sc, if_sc, lof_sc, ae_sc]
MODEL_COLORS  = ["#534AB7", "#1D9E75", "#D85A30", "#BA7517", "#185FA5"]

print(f"\n  Loaded results: {len(y):,} test samples, {y.sum()} fraud cases ({y.mean()*100:.3f}%)")

# ─────────────────────────────────────────────────────
# Fig 1: Real anomaly score distributions for each model
# ─────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor='white')
axes = axes.flatten()

for i, (name, scores, color) in enumerate(zip(MODEL_NAMES, MODEL_SCORES, MODEL_COLORS)):
    ax = axes[i]
    ax.set_facecolor('#F8F9FA')
    normal_sc = scores[y == 0]
    fraud_sc  = scores[y == 1]
    bins = np.linspace(scores.min(), np.percentile(scores, 99), 60)
    ax.hist(normal_sc, bins=bins, alpha=0.6, color='#2980B9', density=True, label='Normal')
    ax.hist(fraud_sc,  bins=bins, alpha=0.7, color='#E74C3C', density=True, label='Fraud')
    ax.set_title(name, fontsize=11, fontweight='bold', color=color)
    ax.set_xlabel('Anomaly Score', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

axes[5].axis('off')
fig.suptitle('Anomaly Score Distributions — Normal vs Fraud (Real Results from creditcard.csv)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'fig_score_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [1/5] Score distributions saved (YOUR real scores)")

# ─────────────────────────────────────────────────────
# Fig 2: PR-AUC bar chart — real values
# ─────────────────────────────────────────────────────
pr_aucs  = [average_precision_score(y, sc) for sc in MODEL_SCORES]
roc_aucs = [roc_auc_score(y, sc)           for sc in MODEL_SCORES]

fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='white')

for ax, values, title, ylabel in [
    (axes[0], pr_aucs,  'PR-AUC (Primary Metric)', 'PR-AUC'),
    (axes[1], roc_aucs, 'ROC-AUC',                 'ROC-AUC'),
]:
    ax.set_facecolor('#F8F9FA')
    bars = ax.bar(MODEL_NAMES, values, color=MODEL_COLORS, alpha=0.85, width=0.55, edgecolor='white')
    for bar, val in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    if ylabel == 'PR-AUC':
        ax.axhline(y.mean(), color='red', ls='--', lw=1.5, label=f'Random baseline ({y.mean():.4f})')
        ax.legend(fontsize=9)
    ax.set_ylim(0, max(values)*1.18)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticklabels(MODEL_NAMES, rotation=15, ha='right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

fig.suptitle('Model Performance Comparison — Real Results from creditcard.csv',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'fig_metric_bars.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [2/5] Metric bar charts saved (YOUR real PR-AUC and ROC-AUC)")

# ─────────────────────────────────────────────────────
# Fig 3: Precision-Recall curves (per model, real)
# ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6), facecolor='white')
ax.set_facecolor('#F8F9FA')

for name, scores, color in zip(MODEL_NAMES, MODEL_SCORES, MODEL_COLORS):
    prec, rec, _ = precision_recall_curve(y, scores)
    ap = average_precision_score(y, scores)
    ax.plot(rec, prec, color=color, lw=2, label=f'{name} (AP={ap:.3f})')

ax.axhline(y.mean(), color='gray', ls='--', lw=1.2, label=f'Random (AP={y.mean():.3f})')
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves — All Models\n(Credit Card Fraud dataset)', fontsize=12, fontweight='bold')
ax.legend(fontsize=10, loc='upper right')
ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
ax.grid(True, alpha=0.25)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'fig_pr_curves.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [3/5] PR curves saved (YOUR real curves)")

# ─────────────────────────────────────────────────────
# Fig 4: ROC curves (per model, real)
# ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6), facecolor='white')
ax.set_facecolor('#F8F9FA')

for name, scores, color in zip(MODEL_NAMES, MODEL_SCORES, MODEL_COLORS):
    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)
    ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC={auc:.3f})')

ax.plot([0,1],[0,1], 'k--', lw=1, alpha=0.5, label='Random')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — All Models\n(Credit Card Fraud dataset)', fontsize=12, fontweight='bold')
ax.legend(fontsize=10, loc='lower right')
ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
ax.grid(True, alpha=0.25)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'fig_roc_curves.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [4/5] ROC curves saved (YOUR real curves)")

# ─────────────────────────────────────────────────────
# Fig 5: F1 / Precision / Recall grouped bar chart
# ─────────────────────────────────────────────────────
def best_f1_threshold(scores, y_true):
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1s = np.where((prec[:-1]+rec[:-1])>0,
                   2*prec[:-1]*rec[:-1]/(prec[:-1]+rec[:-1]), 0)
    idx = np.argmax(f1s)
    y_pred = (scores >= thr[idx]).astype(int)
    from sklearn.metrics import precision_score, recall_score, f1_score
    return (precision_score(y_true, y_pred, zero_division=0),
            recall_score(y_true, y_pred, zero_division=0),
            f1_score(y_true, y_pred, zero_division=0))

metrics = [best_f1_threshold(sc, y) for sc in MODEL_SCORES]
precisions = [m[0] for m in metrics]
recalls    = [m[1] for m in metrics]
f1s        = [m[2] for m in metrics]

x = np.arange(len(MODEL_NAMES))
width = 0.26

fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
ax.set_facecolor('#F8F9FA')
b1 = ax.bar(x - width, precisions, width, label='Precision', color='#4472C4', alpha=0.85)
b2 = ax.bar(x,          f1s,        width, label='F1-Score',  color='#ED7D31', alpha=0.85)
b3 = ax.bar(x + width,  recalls,    width, label='Recall',    color='#A9D18E', alpha=0.85)

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        if h > 0.01:
            ax.text(bar.get_x()+bar.get_width()/2, h+0.008,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(MODEL_NAMES, fontsize=10)
ax.set_ylabel('Score', fontsize=12)
ax.set_ylim(0, 1.0)
ax.set_title('Precision, F1, and Recall at Optimal Threshold\n(Credit Card Fraud dataset — real results)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=11)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'fig_precision_recall_f1.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [5/5] Precision/Recall/F1 bar chart saved (YOUR real metrics)")

print(f"\nAll 5 figures saved to: {PLOTS_DIR}")
print("\nFigures generated from YOUR creditcard.csv results:")
for f in sorted(os.listdir(PLOTS_DIR)):
    if f.startswith('fig_') and not f.startswith('fig_lof') \
       and not f.startswith('fig_ocsvm') and not f.startswith('fig_knn') \
       and not f.startswith('fig_isolation') and not f.startswith('fig_preproc') \
       and not f.startswith('fig_autoen') and not f.startswith('fig_score_dist'):
        print(f"  {f}")
