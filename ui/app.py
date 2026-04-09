import sys, os, threading, traceback
import numpy as np

_HERE    = os.path.dirname(os.path.abspath(__file__))
_ROOT    = os.path.abspath(os.path.join(_HERE, '..'))
_SRC     = os.path.join(_ROOT, 'src')
_RESULTS = os.path.join(_ROOT, 'results')

_CSV_CANDIDATES = [
    os.path.join(_ROOT, 'data', 'raw', 'creditcard.csv'),
    os.path.join(_ROOT, 'data', 'creditcard.csv'),
    os.path.join(_ROOT, 'creditcard.csv'),
    os.path.join(_HERE,  'creditcard.csv'),
]
_DEFAULT_CSV = next((p for p in _CSV_CANDIDATES if os.path.exists(p)), _CSV_CANDIDATES[0])

_HTML = os.path.join(_HERE, 'templates', 'index.html')
if not os.path.exists(_HTML):
    _HTML = os.path.join(_HERE, 'index.html')

sys.path.insert(0, _SRC)

from flask import Flask, request, jsonify, send_from_directory, Response
import json

def _to_python(obj):
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_python(v) for v in obj]
    if hasattr(obj, 'item'):
        return obj.item()
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    return obj

def safe_jsonify(data):
    return Response(json.dumps(_to_python(data)), mimetype="application/json")

app = Flask(__name__)

pipeline_state = {
    "status": "idle",
    "log": [],
    "metrics": {},
    "dataset_info": {},
    "error": None,
}
pipeline_lock = threading.Lock()


def log(msg):
    with pipeline_lock:
        pipeline_state["log"].append(str(msg))
    print(msg)


@app.route("/")
def index():
    with open(_HTML, "r", encoding="utf-8") as f:
        html = f.read()
    html = html.replace('value="data/raw/creditcard.csv"', f'value="{_DEFAULT_CSV}"')
    html = html.replace('placeholder="data/raw/creditcard.csv"', f'placeholder="{_DEFAULT_CSV}"')
    return Response(html, mimetype="text/html")


@app.route("/api/status")
def api_status():
    with pipeline_lock:
        return safe_jsonify(dict(pipeline_state))


@app.route("/api/run", methods=["POST"])
def api_run():
    body = request.json or {}
    with pipeline_lock:
        if pipeline_state["status"] == "running":
            return safe_jsonify({"error": "already running"}), 400
        pipeline_state["status"]  = "running"
        pipeline_state["log"]     = []
        pipeline_state["metrics"] = {}
        pipeline_state["error"]   = None
    threading.Thread(target=_run_pipeline, kwargs=body, daemon=True).start()
    return safe_jsonify({"started": True})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with pipeline_lock:
        pipeline_state.update(status="idle", log=[], metrics={}, dataset_info={}, error=None)
    return safe_jsonify({"ok": True})


@app.route("/results/plots/<path:filename>")
def serve_plot(filename):
    return send_from_directory(os.path.join(_RESULTS, "plots"), filename)


def _find_csv(data_path):
    if data_path and os.path.exists(data_path):
        return data_path
    for p in _CSV_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def _run_pipeline(data_path="", no_tune=True, max_normal=30000,
                  nu=0.05, gamma="scale", k=10, aggregation="kth",
                  ae_epochs=50, **_):
    try:
        from data_preprocessing import load_and_preprocess
        from model_ocsvm import OneClassSVMDetector
        from model_knn import KNNAnomalyDetector
        from model_iforest_lof import IsolationForestDetector, LOFDetector
        from model_autoencoder import AutoencoderDetector
        from evaluation import Evaluator, make_val_split

        plots_dir  = os.path.join(_RESULTS, "plots")
        scores_dir = os.path.join(_RESULTS, "scores")
        tables_dir = os.path.join(_RESULTS, "tables")
        for d in [plots_dir, scores_dir, tables_dir]:
            os.makedirs(d, exist_ok=True)

        log("[ 1/7 ] Loading dataset...")
        log(f"         Project root: {_ROOT}")

        resolved     = _find_csv(data_path)
        use_synthetic = resolved is None

        if use_synthetic:
            log("         CSV not found. Searched:")
            for p in _CSV_CANDIDATES:
                log(f"           {p}")
            log("         Falling back to synthetic data (2% anomaly rate).")
            X_tr, X_te, y_tr, y_te, X_trn, sc, feats = _make_synthetic(int(max_normal))
        else:
            log(f"         Found: {resolved}")
            X_tr, X_te, y_tr, y_te, X_trn, sc, feats = load_and_preprocess(
                resolved, dataset="creditcard", max_train_normal=int(max_normal))

        with pipeline_lock:
            pipeline_state["dataset_info"] = {
                "n_train":    len(X_tr),
                "n_test":     len(X_te),
                "n_anomaly":  int(y_te.sum()),
                "anom_rate":  round(float(y_te.mean() * 100), 3),
                "n_features": len(feats),
                "synthetic":  use_synthetic,
            }
        log(f"         Train={len(X_tr):,}  Test={len(X_te):,}  "
            f"Anomaly rate={y_te.mean()*100:.3f}%")

        log("[ 2/7 ] Creating validation / final test split...")
        X_val, X_fin, y_val, y_fin = make_val_split(X_te, y_te, val_fraction=0.3)
        log(f"         Val={len(X_val):,}  Final={len(X_fin):,}")

        log("[ 3/7 ] Training One-Class SVM...")
        svm = OneClassSVMDetector(nu=float(nu), gamma=gamma)
        svm.fit(X_trn)
        svm_thr    = svm.find_threshold(X_val, y_val)
        svm_scores = svm.score(X_fin)
        np.save(os.path.join(scores_dir, "svm_scores.npy"), svm_scores)
        log(f"         Done. Threshold={svm_thr:.4f}")

        log("[ 4/7 ] Training kNN baseline...")
        knn = KNNAnomalyDetector(k=int(k), aggregation=aggregation)
        knn.fit(X_trn)
        knn_thr    = knn.find_threshold(X_val, y_val)
        knn_scores = knn.score(X_fin)
        np.save(os.path.join(scores_dir, "knn_scores.npy"), knn_scores)
        log(f"         Done. Threshold={knn_thr:.4f}")

        log("[ 5/7 ] Training Isolation Forest...")
        iforest = IsolationForestDetector()
        iforest.fit(X_tr)
        if_thr    = iforest.find_threshold(X_val, y_val)
        if_scores = iforest.score(X_fin)
        np.save(os.path.join(scores_dir, "iforest_scores.npy"), if_scores)
        log(f"         Done. Threshold={if_thr:.4f}")

        log("[ 5/7 ] Training LOF...")
        lof = LOFDetector()
        lof.fit(X_trn)
        lof_thr    = lof.find_threshold(X_val, y_val)
        lof_scores = lof.score(X_fin)
        np.save(os.path.join(scores_dir, "lof_scores.npy"), lof_scores)
        log(f"         Done. Threshold={lof_thr:.4f}")

        log("[ 6/7 ] Training Autoencoder...")
        ae = AutoencoderDetector(epochs=int(ae_epochs), patience=5)
        ae.fit(X_trn)
        ae_thr    = ae.find_threshold(X_val, y_val)
        ae_scores = ae.score(X_fin)
        np.save(os.path.join(scores_dir, "ae_scores.npy"), ae_scores)
        np.save(os.path.join(scores_dir, "y_final.npy"), y_fin)
        log(f"         Done. Threshold={ae_thr:.6f}")

        log("[ 7/7 ] Evaluating and saving plots...")
        ev = Evaluator(y_fin)
        ev.add_model("One-Class SVM",    svm_scores, threshold=svm_thr, verbose=False)
        ev.add_model("kNN baseline",     knn_scores, threshold=knn_thr, verbose=False)
        ev.add_model("Isolation Forest", if_scores,  threshold=if_thr,  verbose=False)
        ev.add_model("LOF",              lof_scores, threshold=lof_thr, verbose=False)
        ev.add_model("Autoencoder",      ae_scores,  threshold=ae_thr,  verbose=False)

        ev.plot_curves(os.path.join(plots_dir, "curves.png"))
        ev.plot_confusion_matrices(os.path.join(plots_dir, "confusion_matrices.png"))
        ev.export_table(os.path.join(tables_dir, "comparison_table.csv"))

        metrics_out = {}
        for r in ev.results:
            metrics_out[r["model"]] = {
                "precision": round(r["precision"], 4),
                "recall":    round(r["recall"],    4),
                "f1":        round(r["f1"],         4),
                "roc_auc":   round(r["roc_auc"],   4),
                "pr_auc":    round(r["pr_auc"],     4),
                "threshold": round(r["threshold"],  4),
                "tp": r["tp"], "fp": r["fp"],
                "tn": r["tn"], "fn": r["fn"],
            }

        with pipeline_lock:
            pipeline_state["metrics"] = metrics_out
            pipeline_state["status"]  = "done"

        log("─────────────────────────────────────")
        log("Pipeline complete. Results ready.")

    except Exception as e:
        with pipeline_lock:
            pipeline_state["status"] = "error"
            pipeline_state["error"]  = str(e)
        log(f"ERROR: {e}")
        log(traceback.format_exc())


def _make_synthetic(max_normal):
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(42)
    n, nf = 15_000, 30
    na, nn = int(n * 0.02), int(n * 0.98)
    X = np.vstack([rng.normal(0, 1, (nn, nf)), rng.normal(2.5, 1.5, (na, nf))])
    y = np.array([0] * nn + [1] * na)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    s = int(len(X) * 0.8)
    Xtr, Xte, ytr, yte = X[:s], X[s:], y[:s], y[s:]
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    Xtrn = Xtr[ytr == 0]
    if len(Xtrn) > max_normal:
        Xtrn = Xtrn[rng.choice(len(Xtrn), max_normal, replace=False)]
    return Xtr, Xte, ytr, yte, Xtrn, sc, [f"V{i}" for i in range(1, nf + 1)]


if __name__ == "__main__":
    print(f"\n  CSE575 Anomaly Detection Dashboard")
    print(f"  Project root : {_ROOT}")
    print(f"  Searching for CSV:")
    for p in _CSV_CANDIDATES:
        status = "FOUND" if os.path.exists(p) else "not found"
        print(f"    [{status}] {p}")
    print(f"  Open http://localhost:5000\n")
    app.run(debug=False, port=5000)