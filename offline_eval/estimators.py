"""
Estimation Layer:
- Pure-Python L2-regularized Logistic Regression (Newton-Raphson / IRLS) supporting soft targets in [0, 1]
- Post-hoc cardinal calibration: Temperature scaling & Isotonic Regression (PAVA)
- Estimators:
  1. ConfidenceBaseline: 1 - conf(x)
  2. BinaryDisagreementEstimator: single head trained on binary D(x) against same-family teacher
  3. TwoHeadSoftEstimator: decoupled Head 1 (p_hat_D) and Head 2 (u_hat_P) trained on soft targets
     from K-ensemble teacher, with target-swappable valuation v_hat_m(phi) = p_hat_D - alpha_m * u_hat_P
"""

from __future__ import annotations
import math
from typing import List, Tuple, Optional
from simulator import QueryRecord, sigmoid


def _solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small d x d systems."""
    d = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(d):
        # Partial pivot
        pivot = max(range(col, d), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for j in range(col, d + 1):
            M[col][j] /= diag
        for r in range(d):
            if r != col:
                factor = M[r][col]
                for j in range(col, d + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][d] for i in range(d)]


class SoftLogisticRegression:
    """L2-regularized logistic regression with soft BCE loss via Newton-Raphson (IRLS)."""

    def __init__(self, l2_reg: float = 1.0, max_iter: int = 35, tol: float = 1e-6):
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.tol = tol
        self.weights: List[float] = []
        self.temp: float = 1.0
        self.bias_shift: float = 0.0
        self.iso_x: Optional[List[float]] = None
        self.iso_y: Optional[List[float]] = None

    def fit(self, X: List[List[float]], y: List[float]) -> "SoftLogisticRegression":
        n = len(X)
        d = len(X[0])
        w = [0.0] * d
        lam = self.l2_reg / n

        for _ in range(self.max_iter):
            grad = [0.0] * d
            H = [[0.0] * d for _ in range(d)]
            for i in range(n):
                xi = X[i]
                yi = y[i]
                z = sum(w[j] * xi[j] for j in range(d))
                p = sigmoid(z)
                diff = (p - yi) / n
                weight = max(p * (1.0 - p), 1e-6) / n
                for j in range(d):
                    grad[j] += diff * xi[j]
                    xij_w = weight * xi[j]
                    for k in range(j, d):
                        H[j][k] += xij_w * xi[k]
            # Symmetrize and add L2 penalty (skip intercept j=0)
            for j in range(d):
                for k in range(j):
                    H[j][k] = H[k][j]
                if j > 0:
                    grad[j] += lam * w[j]
                    H[j][j] += lam
                else:
                    H[j][j] += 1e-8

            step = _solve_linear_system(H, grad)
            max_step = max(abs(s) for s in step)
            for j in range(d):
                w[j] -= step[j]
            if max_step < self.tol:
                break

        self.weights = w
        self.temp = 1.0
        self.bias_shift = 0.0
        self.iso_x = None
        self.iso_y = None
        return self

    def raw_logit(self, x: List[float]) -> float:
        return sum(self.weights[j] * x[j] for j in range(len(self.weights)))

    def calibrate_temperature(self, X_val: List[List[float]], y_val: List[float]) -> None:
        """Platt / temperature scaling: fit a, b in sigmoid(a * logit + b) minimizing soft BCE."""
        logits = [self.raw_logit(x) for x in X_val]
        n = len(logits)
        a, b = 1.0, 0.0
        for _ in range(30):
            g0 = g1 = h00 = h01 = h11 = 0.0
            for l, y in zip(logits, y_val):
                p = sigmoid(a * l + b)
                d = (p - y) / n
                w = max(p * (1.0 - p), 1e-6) / n
                g0 += d * l
                g1 += d
                h00 += w * l * l
                h01 += w * l
                h11 += w
            h00 += 1e-4
            h11 += 1e-4
            det = h00 * h11 - h01 * h01
            if abs(det) < 1e-12:
                break
            da = (h11 * g0 - h01 * g1) / det
            db = (-h01 * g0 + h00 * g1) / det
            a = max(0.05, min(10.0, a - da))
            b = max(-5.0, min(5.0, b - db))
            if abs(da) + abs(db) < 1e-6:
                break
        self.temp = 1.0 / a
        self.bias_shift = b

    def calibrate_isotonic(self, X_val: List[List[float]], y_val: List[float]) -> None:
        """Pool Adjacent Violators Algorithm (PAVA) isotonic calibration."""
        pairs = sorted((sigmoid(self.raw_logit(x)), y) for x, y in zip(X_val, y_val))
        # Blocks: [sum_y, count, min_x, max_x]
        blocks: List[List[float]] = []
        for x_val, y_val_i in pairs:
            blocks.append([y_val_i, 1.0, x_val, x_val])
            while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
                b2 = blocks.pop()
                b1 = blocks.pop()
                blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2], b2[3]])
        self.iso_x = [0.5 * (b[2] + b[3]) for b in blocks]
        self.iso_y = [b[0] / b[1] for b in blocks]

    def predict_proba(self, x: List[float]) -> float:
        l = self.raw_logit(x)
        if self.iso_x is not None and self.iso_y is not None:
            p_raw = sigmoid(l)
            # Linear interpolation on isotonic knots
            xs, ys = self.iso_x, self.iso_y
            if p_raw <= xs[0]:
                return ys[0]
            if p_raw >= xs[-1]:
                return ys[-1]
            lo, hi = 0, len(xs) - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if xs[mid] <= p_raw:
                    lo = mid
                else:
                    hi = mid
            denom = xs[hi] - xs[lo]
            if denom < 1e-12:
                return ys[lo]
            frac = (p_raw - xs[lo]) / denom
            return ys[lo] + frac * (ys[hi] - ys[lo])
        return sigmoid(l / self.temp + self.bias_shift)


class ConfidenceBaseline:
    """Simple baseline: uncertainty score = 1 - confidence (feature index 1)."""

    def predict_valuation(self, rec: QueryRecord, alpha: float = 0.0) -> float:
        return 1.0 - rec.features[1]


class BinaryDisagreementEstimator:
    """Baseline from Routing Without Labels: binary disagreement against single same-family teacher."""

    def __init__(self, l2_reg: float = 1.0):
        self.model = SoftLogisticRegression(l2_reg=l2_reg)

    def fit(self, train: List[QueryRecord], val: List[QueryRecord]) -> "BinaryDisagreementEstimator":
        X_tr = [r.features for r in train]
        y_tr = [r.d_binary_same for r in train]
        self.model.fit(X_tr, y_tr)
        X_va = [r.features for r in val]
        y_va = [r.d_binary_same for r in val]
        self.model.calibrate_temperature(X_va, y_va)
        return self

    def predict_valuation(self, rec: QueryRecord, alpha: float = 0.0) -> float:
        return self.model.predict_proba(rec.features)


class TwoHeadSoftEstimator:
    """
    Proposed Estimation Layer (Section 2):
    - Head 1: p_hat_D(phi) approx E[d(x) | phi] approx e_C(phi)
    - Head 2: u_hat_P(phi) approx E[u_P(x) | phi] approx e_P(phi)
    - Target-swappable valuation: v_hat_m(phi) = p_hat_D(phi) - alpha_m * u_hat_P(phi)
    """

    def __init__(self, l2_reg: float = 1.0, calibration: str = "temperature"):
        self.head_d = SoftLogisticRegression(l2_reg=l2_reg)
        self.head_u = SoftLogisticRegression(l2_reg=l2_reg)
        self.calibration = calibration

    def fit(self, train: List[QueryRecord], val: List[QueryRecord]) -> "TwoHeadSoftEstimator":
        X_tr = [r.features for r in train]
        y_d_tr = [r.d_soft_cross for r in train]
        y_u_tr = [r.u_teacher_cross for r in train]

        self.head_d.fit(X_tr, y_d_tr)
        self.head_u.fit(X_tr, y_u_tr)

        X_va = [r.features for r in val]
        y_d_va = [r.d_soft_cross for r in val]
        y_u_va = [r.u_teacher_cross for r in val]

        if self.calibration == "temperature":
            self.head_d.calibrate_temperature(X_va, y_d_va)
            self.head_u.calibrate_temperature(X_va, y_u_va)
        elif self.calibration == "isotonic":
            self.head_d.calibrate_isotonic(X_va, y_d_va)
            self.head_u.calibrate_isotonic(X_va, y_u_va)
        return self

    def predict_heads(self, rec: QueryRecord) -> Tuple[float, float]:
        p_d = self.head_d.predict_proba(rec.features)
        u_p = self.head_u.predict_proba(rec.features)
        return p_d, u_p

    def predict_valuation(self, rec: QueryRecord, alpha: float = 0.0) -> float:
        p_d, u_p = self.predict_heads(rec)
        return p_d - alpha * u_p


def compute_ece(preds: List[float], targets: List[float], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) on continuous or binary targets."""
    bins = [[] for _ in range(n_bins)]
    for p, t in zip(preds, targets):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx].append((p, t))
    n = len(preds)
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_p = sum(x[0] for x in b) / len(b)
        avg_t = sum(x[1] for x in b) / len(b)
        ece += (len(b) / n) * abs(avg_p - avg_t)
    return ece


class SC1EmpiricalCalibrator:
    """
    Fix 1 (Label-Free Empirical SC-1 Posterior Calibrator):
    Fits P(C1 = C2 | p_hat_D) and E[d_soft | p_hat_D, I[C1 != C2]] on unlabeled validation
    queries using only the offline teacher soft disagreement d_soft_cross.
    Captures correlated cheap-model errors and avoids idealized independent-sample overestimation.
    """

    def __init__(self, l2_reg: float = 1.0):
        self.agree_model = SoftLogisticRegression(l2_reg=l2_reg)
        self.post_err_model = SoftLogisticRegression(l2_reg=l2_reg)

    def fit(self, val_records: List[QueryRecord], p_d_val: List[float]) -> "SC1EmpiricalCalibrator":
        X_ag = [[1.0, pd] for pd in p_d_val]
        y_ag = [float(r.c_agree_c2) for r in val_records]
        self.agree_model.fit(X_ag, y_ag)

        X_pe = [[1.0, pd, 1.0 - float(r.c_agree_c2)] for pd, r in zip(p_d_val, val_records)]
        y_pe = [r.d_soft_cross for r in val_records]
        self.post_err_model.fit(X_pe, y_pe)
        return self

    def predict(self, p_d: float) -> Tuple[float, float, float]:
        """Return (p_agree, e_c_given_agree, e_c_given_disagree)."""
        p_agree = self.agree_model.predict_proba([1.0, p_d])
        e_agree = self.post_err_model.predict_proba([1.0, p_d, 0.0])
        e_disagree = self.post_err_model.predict_proba([1.0, p_d, 1.0])
        return p_agree, e_agree, e_disagree


def estimate_alpha_label_free(
    probe_records: List[QueryRecord],
    target: str = "front",
    gamma: float = 1.0,
    consensus_thresh: float = 0.15,
    max_alpha: float = 2.0,
) -> float:
    """
    Fix 2 (Label-Free Auto-Calibration of alpha_m):
    Uses a small unlabeled probe set (e.g. 150-200 val queries) where the K-ensemble teacher P
    has high consensus (u_P <= consensus_thresh) to estimate e_m / e_P without ground-truth labels:
      e_hat_m approx mean_{u_P <= thresh}[ I[y_Tm != y_P_maj] ]
      e_hat_P approx mean[ u_P ]
      alpha_m = gamma * clip(e_hat_m / e_hat_P, 0.0, max_alpha)
    """
    if not probe_records:
        return 0.5
    e_p_hat = sum(r.u_teacher_cross for r in probe_records) / len(probe_records)
    high_cons = [r for r in probe_records if r.u_teacher_cross <= consensus_thresh]
    if len(high_cons) < 10:
        high_cons = sorted(probe_records, key=lambda r: r.u_teacher_cross)[: max(10, len(probe_records) // 4)]

    if target == "mid":
        e_m_hat = sum(r.t_mid_disagree_p for r in high_cons) / len(high_cons)
    else:
        e_m_hat = sum(r.t_front_disagree_p for r in high_cons) / len(high_cons)

    ratio = e_m_hat / max(e_p_hat, 0.05)
    return max(0.0, min(max_alpha, gamma * ratio))


class CostPredictorHead:
    """
    Section 2.4 (Per-Query Cost Predictor Design):
    Lightweight CPU log-linear ridge regression head k_hat_m(phi) trained on post-answer
    features phi(x) (including cheap model's generated log-length at feature index 3,
    entropy, confidence, difficulty cues) to predict log realized token/dollar cost
    log k_m(x) with zero accuracy labels and zero extra prefill GPU overhead.
    """

    def __init__(self, l2_reg: float = 1.0):
        self.l2_reg = l2_reg
        self.weights: List[float] = []
        self.smearing_factor: float = 1.0  # Duan's smearing correction for E[exp(eps)]

    def fit(self, X: List[List[float]], costs: List[float]) -> "CostPredictorHead":
        n = len(X)
        d = len(X[0])
        y = [math.log(max(c, 1e-6)) for c in costs]
        lam = self.l2_reg / max(n, 1)

        # Normal equations: (X^T X / n + lam * I) w = X^T y / n
        XtX = [[0.0] * d for _ in range(d)]
        Xty = [0.0] * d
        for xi, yi in zip(X, y):
            for j in range(d):
                Xty[j] += (xi[j] * yi) / n
                xij = xi[j] / n
                for k in range(j, d):
                    XtX[j][k] += xij * xi[k]
        for j in range(d):
            for k in range(j):
                XtX[j][k] = XtX[k][j]
            if j > 0:
                XtX[j][j] += lam
            else:
                XtX[j][j] += 1e-8

        self.weights = _solve_linear_system(XtX, Xty)
        # Duan's smearing estimator so E[k_hat(phi)] = E[k] (unbiased in dollar space)
        residuals = [yi - sum(self.weights[j] * xi[j] for j in range(d)) for xi, yi in zip(X, y)]
        self.smearing_factor = sum(math.exp(r) for r in residuals) / max(n, 1)
        return self

    def predict_cost(self, x: List[float]) -> float:
        log_c = sum(self.weights[j] * x[j] for j in range(len(self.weights)))
        log_c = max(-4.0, min(4.0, log_c))
        return self.smearing_factor * math.exp(log_c)
