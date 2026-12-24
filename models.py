import numpy as np


class BayesianKnowledgeTracing:
    def __init__(self, default_l0=0.30, default_t=0.15, default_g=0.20, default_s=0.15):
        self.default_params = (default_l0, default_t, default_g, default_s)
        self.params = {}

    def fit(self, df):
        if df is None or df.empty:
            return self
        for skill_id, group in df.groupby("skill_id"):
            y = group["correct"].values.astype(float)
            n = len(y)
            if n < 5:
                self.params[skill_id] = self.default_params
                continue
            first_acc = float(np.mean(y[: max(1, n // 4)]))
            last_acc = float(np.mean(y[-max(1, n // 4) :]))
            p_l0 = float(np.clip(first_acc, 0.05, 0.85))
            p_t = float(np.clip((last_acc - first_acc) * 0.5 + 0.10, 0.02, 0.45))
            p_g = float(np.clip((1.0 - p_l0) * 0.25, 0.05, 0.35))
            p_s = float(np.clip((1.0 - last_acc) * 0.25, 0.03, 0.30))
            self.params[skill_id] = (p_l0, p_t, p_g, p_s)
        return self

    def step_update(self, p_known, correct=1, p_t=0.15, p_g=0.20, p_s=0.15):
        p_known = float(np.clip(p_known, 1e-6, 1.0 - 1e-6))
        if int(correct) == 1:
            num = p_known * (1.0 - p_s)
            den = num + (1.0 - p_known) * p_g
        else:
            num = p_known * p_s
            den = num + (1.0 - p_known) * (1.0 - p_g)
        p_posterior = num / max(den, 1e-9)
        p_next = p_posterior + (1.0 - p_posterior) * p_t
        p_correct_next = p_next * (1.0 - p_s) + (1.0 - p_next) * p_g
        return float(np.clip(p_next, 0.0, 1.0)), float(np.clip(p_correct_next, 0.0, 1.0))

    def predict_sequence(self, skill_ids, responses):
        mastery_by_skill = {}
        preds = []
        for sk, r in zip(skill_ids, responses):
            p_l0, p_t, p_g, p_s = self.params.get(sk, self.default_params)
            p_curr = mastery_by_skill.get(sk, p_l0)
            p_next, p_corr = self.step_update(p_curr, r, p_t, p_g, p_s)
            mastery_by_skill[sk] = p_next
            preds.append(p_corr)
        return np.array(preds, dtype=float)


class LogisticRegressionScratch:
    def __init__(self, w=None, b=0.0):
        self.w = np.asarray(w, dtype=float) if w is not None else None
        self.b = float(b)
        self.loss_history = []

    @staticmethod
    def _sigmoid(z):
        z_clip = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def compute_loss(self, y_true, y_pred):
        eps = 1e-9
        y_p = np.clip(y_pred, eps, 1.0 - eps)
        return float(-np.mean(y_true * np.log(y_p) + (1.0 - y_true) * np.log(1.0 - y_p)))

    def fit(self, X, y, lr=0.05, epochs=300, l2_reg=1e-4):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features, dtype=float)
        self.b = 0.0
        self.loss_history = []

        for _ in range(epochs):
            linear = X @ self.w + self.b
            y_hat = self._sigmoid(linear)
            loss = self.compute_loss(y, y_hat) + 0.5 * l2_reg * float(np.sum(self.w ** 2))
            self.loss_history.append(loss)

            error = y_hat - y
            dw = (X.T @ error) / n_samples + l2_reg * self.w
            db = float(np.mean(error))

            self.w -= lr * dw
            self.b -= lr * db

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return self._sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class NeuralNetScratch:
    def __init__(self, w1=None, b1=None, w2=None, b2=None, hidden_dim=32, seed=42):
        self.w1 = np.asarray(w1, dtype=float) if w1 is not None else None
        self.b1 = np.asarray(b1, dtype=float) if b1 is not None else None
        self.w2 = np.asarray(w2, dtype=float) if w2 is not None else None
        self.b2 = float(np.asarray(b2).item()) if b2 is not None else 0.0
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.loss_history = []

    @staticmethod
    def _sigmoid(z):
        z_clip = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    @staticmethod
    def _relu(z):
        return np.maximum(0.0, z)

    def compute_loss(self, y_true, y_pred):
        eps = 1e-9
        y_p = np.clip(y_pred, eps, 1.0 - eps)
        return float(-np.mean(y_true * np.log(y_p) + (1.0 - y_true) * np.log(1.0 - y_p)))

    def fit(self, X, y, lr=0.02, epochs=80, batch_size=256):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n_samples, input_dim = X.shape

        rng = np.random.RandomState(self.seed)
        self.w1 = rng.randn(input_dim, self.hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, self.hidden_dim), dtype=float)
        self.w2 = rng.randn(self.hidden_dim, 1) * np.sqrt(2.0 / self.hidden_dim)
        self.b2 = np.zeros((1, 1), dtype=float)
        self.loss_history = []

        for _ in range(epochs):
            perm = rng.permutation(n_samples)
            X_shuf = X[perm]
            y_shuf = y[perm]

            for start in range(0, n_samples, batch_size):
                xb = X_shuf[start : start + batch_size]
                yb = y_shuf[start : start + batch_size]
                m = xb.shape[0]

                z1 = xb @ self.w1 + self.b1
                a1 = self._relu(z1)
                z2 = a1 @ self.w2 + self.b2
                a2 = self._sigmoid(z2)

                dz2 = a2 - yb
                dw2 = (a1.T @ dz2) / m
                db2 = np.sum(dz2, axis=0, keepdims=True) / m

                da1 = dz2 @ self.w2.T
                dz1 = da1 * (z1 > 0.0).astype(float)
                dw1 = (xb.T @ dz1) / m
                db1 = np.sum(dz1, axis=0, keepdims=True) / m

                self.w2 -= lr * dw2
                self.b2 -= lr * db2
                self.w1 -= lr * dw1
                self.b1 -= lr * db1

            full_pred = self.predict_proba(X).reshape(-1, 1)
            self.loss_history.append(self.compute_loss(y, full_pred))

        self.b2 = float(np.asarray(self.b2).item())
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        z1 = X @ self.w1 + self.b1
        a1 = self._relu(z1)
        z2 = a1 @ self.w2 + self.b2
        return self._sigmoid(z2).ravel()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class KNNScratch:
    def __init__(self, k=15, metric="manhattan"):
        self.k = k
        self.metric = metric
        self.X_ref = None
        self.y_ref = None

    def fit(self, X_ref, y_ref):
        self.X_ref = np.asarray(X_ref, dtype=float)
        self.y_ref = np.asarray(y_ref, dtype=float).ravel()
        return self

    def query_single(self, x):
        x = np.asarray(x, dtype=float).ravel()
        if self.metric == "euclidean":
            dists = np.sqrt(np.sum((self.X_ref - x) ** 2, axis=1))
        elif self.metric == "cosine":
            x_norm = np.linalg.norm(x) + 1e-9
            ref_norms = np.linalg.norm(self.X_ref, axis=1) + 1e-9
            dists = 1.0 - (self.X_ref @ x) / (ref_norms * x_norm)
        else:
            dists = np.sum(np.abs(self.X_ref - x), axis=1)

        idx = np.argpartition(dists, self.k)[: self.k]
        idx = idx[np.argsort(dists[idx])]
        nearest_dists = dists[idx]
        weights = 1.0 / (nearest_dists + 1e-5)
        peer_rate = float(np.sum(weights * self.y_ref[idx]) / np.sum(weights))
        return idx, nearest_dists, peer_rate

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self.query_single(row)[2] for row in X], dtype=float)
