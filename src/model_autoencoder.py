import numpy as np
import time

TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    pass


class _AENet(object if not TORCH_AVAILABLE else __builtins__["object"] if isinstance(__builtins__, dict) else object):
    pass


if TORCH_AVAILABLE:
    class _AENet(nn.Module):
        def __init__(self, input_dim, hidden_dims, bottleneck_dim):
            super().__init__()
            enc_layers = []
            prev = input_dim
            for h in hidden_dims:
                enc_layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)]
                prev = h
            enc_layers.append(nn.Linear(prev, bottleneck_dim))
            self.encoder = nn.Sequential(*enc_layers)

            dec_layers = []
            prev = bottleneck_dim
            for h in reversed(hidden_dims):
                dec_layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)]
                prev = h
            dec_layers.append(nn.Linear(prev, input_dim))
            self.decoder = nn.Sequential(*dec_layers)

        def forward(self, x):
            return self.decoder(self.encoder(x))

        def reconstruct_error(self, x):
            with torch.no_grad():
                x_hat = self.forward(x)
                return ((x - x_hat) ** 2).mean(dim=1)


class AutoencoderDetector:

    def __init__(self, hidden_dims=None, bottleneck_dim=8,
                 epochs=50, batch_size=256, lr=1e-3,
                 patience=5, random_state=42):
        self.hidden_dims   = hidden_dims or [64, 32]
        self.bottleneck_dim = bottleneck_dim
        self.epochs        = epochs
        self.batch_size    = batch_size
        self.lr            = lr
        self.patience      = patience
        self.random_state  = random_state
        self.model         = None
        self.threshold_    = None
        self.best_params_  = {}
        self.train_losses_ = []

        if not TORCH_AVAILABLE:
            print("[AE] WARNING: PyTorch not found. Install with: pip install torch")
            print("[AE] Using PCA-based fallback autoencoder (sklearn).")

    def fit(self, X_train_normal):
        if TORCH_AVAILABLE:
            return self._fit_torch(X_train_normal)
        else:
            return self._fit_pca(X_train_normal)

    def _fit_torch(self, X_train_normal):
        torch.manual_seed(self.random_state)
        input_dim = X_train_normal.shape[1]

        self.model = _AENet(input_dim, self.hidden_dims, self.bottleneck_dim)
        optimizer  = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion  = torch.nn.MSELoss()

        X_tensor = torch.FloatTensor(X_train_normal)
        dataset  = TensorDataset(X_tensor)
        loader   = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        split     = int(len(X_train_normal) * 0.9)
        X_val_t   = X_tensor[split:]
        loader    = DataLoader(TensorDataset(X_tensor[:split]), batch_size=self.batch_size, shuffle=True)

        best_val_loss = np.inf
        patience_cnt  = 0
        best_state    = None

        print(f"[AE] Training on {split:,} samples | "
              f"arch={self.hidden_dims}→{self.bottleneck_dim}→{list(reversed(self.hidden_dims))} | "
              f"epochs={self.epochs}")

        t0 = time.time()
        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(batch), batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(batch)
            train_loss /= split

            self.model.eval()
            with torch.no_grad():
                val_loss = criterion(self.model(X_val_t), X_val_t).item()

            self.train_losses_.append(train_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_cnt  = 0
                best_state    = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_cnt += 1
                if patience_cnt >= self.patience:
                    print(f"[AE] Early stopping at epoch {epoch+1} (val_loss={best_val_loss:.6f})")
                    break

            if (epoch + 1) % 10 == 0:
                print(f"[AE] Epoch {epoch+1:3d}/{self.epochs} | "
                      f"train={train_loss:.6f} | val={val_loss:.6f}")

        if best_state:
            self.model.load_state_dict(best_state)
        print(f"[AE] Training complete in {time.time()-t0:.1f}s")
        return self

    def _fit_pca(self, X_train_normal):
        from sklearn.decomposition import PCA
        n_comp = min(self.bottleneck_dim, X_train_normal.shape[1])
        self.model = PCA(n_components=n_comp, random_state=self.random_state)
        self.model.fit(X_train_normal)
        print(f"[AE] PCA fallback: {n_comp} components, "
              f"explained variance={self.model.explained_variance_ratio_.sum():.3f}")
        return self

    def score(self, X):
        if self.model is None:
            raise RuntimeError("Call fit() before score().")
        if TORCH_AVAILABLE and isinstance(self.model, _AENet):
            self.model.eval()
            X_t = torch.FloatTensor(X)
            with torch.no_grad():
                return self.model.reconstruct_error(X_t).numpy()
        else:
            X_rec = self.model.inverse_transform(self.model.transform(X))
            return ((X - X_rec) ** 2).mean(axis=1)

    def predict(self, X, threshold=None, contamination=0.001):
        scores = self.score(X)
        if threshold is None:
            threshold = np.quantile(scores, 1 - contamination)
        return (scores >= threshold).astype(int)

    def find_threshold(self, X_val, y_val, metric="f1"):
        from sklearn.metrics import precision_recall_curve
        scores = self.score(X_val)
        precision, recall, thresholds = precision_recall_curve(y_val, scores)
        f1s = np.where(
            (precision[:-1] + recall[:-1]) > 0,
            2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]), 0)
        best_idx = np.argmax(f1s) if metric == "f1" else np.argmax(precision[:-1])
        thr = thresholds[best_idx]
        print(f"[AE] Optimal threshold={thr:.6f} "
              f"(F1={f1s[best_idx]:.4f}, P={precision[best_idx]:.4f}, R={recall[best_idx]:.4f})")
        return thr

    def tune(self, X_train_normal, X_val, y_val,
             hidden_dims_options=None, bottleneck_options=None, verbose=True):
        if hidden_dims_options is None:
            hidden_dims_options = [[64, 32], [128, 64, 32]]
        if bottleneck_options is None:
            bottleneck_options = [8, 16]

        print(f"[AE] Tuning: {len(hidden_dims_options)} arch × "
              f"{len(bottleneck_options)} bottleneck = "
              f"{len(hidden_dims_options)*len(bottleneck_options)} combinations")

        from sklearn.metrics import average_precision_score
        best_score  = -np.inf
        best_params = {}
        results     = []

        for hdims in hidden_dims_options:
            for bn in bottleneck_options:
                det = AutoencoderDetector(
                    hidden_dims=hdims, bottleneck_dim=bn,
                    epochs=self.epochs, batch_size=self.batch_size,
                    lr=self.lr, patience=self.patience,
                    random_state=self.random_state,
                )
                det.fit(X_train_normal)
                val_scores = det.score(X_val)
                pr_auc = average_precision_score(y_val, val_scores)
                results.append({"hidden_dims": hdims, "bottleneck": bn, "pr_auc": pr_auc})
                if verbose:
                    print(f"  arch={hdims} bn={bn}  PR-AUC={pr_auc:.4f}")
                if pr_auc > best_score:
                    best_score  = pr_auc
                    best_params = {"hidden_dims": hdims, "bottleneck": bn, "pr_auc": pr_auc}
                    self.model  = det.model

        self.hidden_dims    = best_params["hidden_dims"]
        self.bottleneck_dim = best_params["bottleneck"]
        self.best_params_   = best_params
        print(f"\n[AE] Best → hidden={self.hidden_dims}, "
              f"bottleneck={self.bottleneck_dim}, PR-AUC={best_score:.4f}")
        return best_params, results
