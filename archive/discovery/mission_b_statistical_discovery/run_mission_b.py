# -*- coding: utf-8 -*-
"""
Mission B: Statistical Feature Candidate Discovery
Kaggle Playground 2026-12 (Predicting Employee Attrition)

Strict constraints:
- Uses ONLY train.csv (never reads test.csv or sample_submission.csv)
- Excludes `id` from feature candidates (leakage check only)
- Independent from Mission A (purely data-driven statistical discovery)
- Writes all outputs strictly under mission_b_statistical_discovery/
- Applies Benjamini-Hochberg FDR multiple-testing correction & emphasizes effect sizes
"""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import log_loss, mutual_info_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TRAIN_PATH = PROJECT_ROOT.parents[1] / "data" / "train.csv"
OUT_DIR = SCRIPT_DIR
PLOT_DIR = OUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MI_SAMPLE_SIZE = 100_000
MI_N_NEIGHBORS = 5
EPS = 1e-12

CAT_COLS_RAW = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
]
BOOL_COLS = ["uses_ai_tools_at_work"]
CAT_COLS = CAT_COLS_RAW + BOOL_COLS
TARGET_COL = "attrition"
ID_COL = "id"

# Configure Korean font for matplotlib
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------
def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR q-values preserving input order."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not np.any(valid):
        return out
    pv = np.clip(p[valid], 0.0, 1.0)
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q_ranked = ranked * m / (np.arange(1, m + 1, dtype=np.float64))
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty_like(pv)
    q[order] = q_ranked
    out[valid] = q
    return out


def benjamini_hochberg_log10(log10_pvals: np.ndarray) -> np.ndarray:
    """Compute BH-FDR q-values in log10 space (avoids float64 underflow at 0.0)."""
    lp = np.asarray(log10_pvals, dtype=np.float64)
    out = np.full_like(lp, np.nan)
    valid = np.isfinite(lp)
    if not np.any(valid):
        return out
    lpv = lp[valid]
    m = len(lpv)
    order = np.argsort(lpv)
    ranked = lpv[order]
    log10_ranks = np.log10(np.arange(1, m + 1, dtype=np.float64))
    log10_q = ranked + np.log10(m) - log10_ranks
    log10_q = np.minimum.accumulate(log10_q[::-1])[::-1]
    log10_q = np.minimum(log10_q, 0.0)
    q = np.empty_like(lpv)
    q[order] = log10_q
    out[valid] = q
    return out


def exact_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast exact ROC-AUC (equivalent to sklearn roc_auc_score with average tie ranks)."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Identify unique score runs for exact average tie ranks
    n = len(s_sorted)
    n1 = float(y_sorted.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return 0.5

    # Find boundaries where score changes
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    # Fast path if no ties
    if len(starts) == n:
        pos_rank_sum = float(np.sum(np.flatnonzero(y_sorted == 1.0) + 1.0))
    else:
        avg_ranks = 0.5 * (starts + 1.0 + ends)
        pos_counts = np.add.reduceat(y_sorted, starts)
        pos_rank_sum = float(np.dot(avg_ranks, pos_counts))

    return float((pos_rank_sum - n1 * (n1 + 1.0) * 0.5) / (n1 * n0))


def bernoulli_ll(y: np.ndarray, p: np.ndarray) -> float:
    p_c = np.clip(p, 1e-15, 1.0 - 1e-15)
    return float(np.sum(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))


def fit_logistic_irls(
    X: np.ndarray,
    y: np.ndarray,
    ridge: float = 1e-10,
    max_iter: int = 12,
    tol: float = 1e-7,
    beta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Exact MLE logistic regression via Newton-Raphson IRLS."""
    p_dim = X.shape[1]
    beta = np.zeros(p_dim, dtype=np.float64) if beta_init is None else beta_init.copy()
    eye = ridge * np.eye(p_dim, dtype=np.float64)
    p = None
    cov = np.full((p_dim, p_dim), np.nan)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        g = X.T @ (y - p) - ridge * beta
        Xw = X * w[:, None]
        H = Xw.T @ X + eye
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        beta += step
        if float(np.max(np.abs(step))) < tol:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-12)
    H = (X * w[:, None]).T @ X + eye
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    ll = bernoulli_ll(y, p)
    return beta, p, ll, np.sqrt(np.maximum(np.diag(cov), 0.0))


def fit_logistic_cat_shared_slope(
    codes: np.ndarray,
    k_levels: int,
    z: np.ndarray,
    y: np.ndarray,
    ridge: float = 1e-8,
    max_iter: int = 15,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Exact MLE for logit(p) = alpha_{code} + beta * z using Schur complement."""
    alpha = np.zeros(k_levels, dtype=np.float64)
    beta = 0.0
    # Initialize alpha with smoothed category log-odds
    n_k = np.bincount(codes, minlength=k_levels).astype(np.float64)
    y_k = np.bincount(codes, weights=y, minlength=k_levels)
    p_k = np.clip((y_k + 0.5) / (n_k + 1.0), 1e-4, 1.0 - 1e-4)
    alpha = np.log(p_k / (1.0 - p_k))

    for _ in range(max_iter):
        eta = np.clip(alpha[codes] + beta * z, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        resid = y - p

        g_a = np.bincount(codes, weights=resid, minlength=k_levels) - ridge * alpha
        g_b = float(np.dot(z, resid)) - ridge * beta
        D = np.bincount(codes, weights=w, minlength=k_levels) + ridge
        b = np.bincount(codes, weights=w * z, minlength=k_levels)
        c = float(np.dot(w, z * z)) + ridge

        invD = 1.0 / D
        schur = c - float(np.dot(b * invD, b))
        if abs(schur) < 1e-12:
            d_beta = 0.0
        else:
            d_beta = (g_b - float(np.dot(b * invD, g_a))) / schur
        d_alpha = (g_a - b * d_beta) * invD

        alpha += d_alpha
        beta += d_beta
        if max(float(np.max(np.abs(d_alpha))), abs(d_beta)) < tol:
            break

    eta = np.clip(alpha[codes] + beta * z, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    ll = bernoulli_ll(y, p)
    return alpha, beta, p, ll


def fit_logistic_cat_varying_slope(
    codes: np.ndarray,
    k_levels: int,
    z: np.ndarray,
    y: np.ndarray,
    ridge: float = 1e-8,
    max_iter: int = 15,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact MLE for logit(p) = alpha_{code} + beta_{code} * z (vectorized per-category 1D IRLS)."""
    alpha = np.zeros(k_levels, dtype=np.float64)
    beta = np.zeros(k_levels, dtype=np.float64)
    n_k = np.bincount(codes, minlength=k_levels).astype(np.float64)
    y_k = np.bincount(codes, weights=y, minlength=k_levels)
    p_k = np.clip((y_k + 0.5) / (n_k + 1.0), 1e-4, 1.0 - 1e-4)
    alpha = np.log(p_k / (1.0 - p_k))

    for _ in range(max_iter):
        eta = np.clip(alpha[codes] + beta[codes] * z, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        resid = y - p

        g0 = np.bincount(codes, weights=resid, minlength=k_levels) - ridge * alpha
        g1 = np.bincount(codes, weights=resid * z, minlength=k_levels) - ridge * beta
        h00 = np.bincount(codes, weights=w, minlength=k_levels) + ridge
        h01 = np.bincount(codes, weights=w * z, minlength=k_levels)
        h11 = np.bincount(codes, weights=w * z * z, minlength=k_levels) + ridge

        det = h00 * h11 - h01 * h01
        det = np.where(np.abs(det) < 1e-14, 1e-14, det)
        d_alpha = (h11 * g0 - h01 * g1) / det
        d_beta = (-h01 * g0 + h00 * g1) / det

        alpha += d_alpha
        beta += d_beta
        if max(float(np.max(np.abs(d_alpha))), float(np.max(np.abs(d_beta)))) < tol:
            break

    eta = np.clip(alpha[codes] + beta[codes] * z, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    ll = bernoulli_ll(y, p)
    return alpha, beta, p, ll


def fit_binomial_logistic_weighted(
    X: np.ndarray,
    n_counts: np.ndarray,
    y_counts: np.ndarray,
    ridge: float = 1e-9,
    max_iter: int = 30,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact MLE weighted binomial logistic regression (on sufficient-stat contingency cells)."""
    p_dim = X.shape[1]
    beta = np.zeros(p_dim, dtype=np.float64)
    eye = ridge * np.eye(p_dim, dtype=np.float64)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        g = X.T @ (y_counts - n_counts * p) - ridge * beta
        w = n_counts * np.maximum(p * (1.0 - p), 1e-12)
        H = (X * w[:, None]).T @ X + eye
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        beta += step
        if float(np.max(np.abs(step))) < tol:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    p = np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-15, 1.0 - 1e-15)
    ll = float(np.sum(y_counts * np.log(p) + (n_counts - y_counts) * np.log(1.0 - p)))
    return beta, p, ll


def fit_logistic_4col_fast(
    z1: np.ndarray, z2: np.ndarray, z12: np.ndarray, y: np.ndarray, max_iter: int = 12, tol: float = 1e-7
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Fast exact 4-col IRLS avoiding matrix temp allocations."""
    beta = np.zeros(4, dtype=np.float64)
    ridge = 1e-10
    n = float(len(y))
    p_base = float(y.mean())
    beta[0] = math.log(p_base / (1.0 - p_base))
    H = np.empty((4, 4), dtype=np.float64)
    g = np.empty(4, dtype=np.float64)

    for _ in range(max_iter):
        eta = np.clip(beta[0] + beta[1] * z1 + beta[2] * z2 + beta[3] * z12, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        r = y - p

        g[0] = r.sum() - ridge * beta[0]
        g[1] = np.dot(z1, r) - ridge * beta[1]
        g[2] = np.dot(z2, r) - ridge * beta[2]
        g[3] = np.dot(z12, r) - ridge * beta[3]

        wz1 = w * z1
        wz2 = w * z2
        wz12 = w * z12

        H[0, 0] = w.sum() + ridge
        H[0, 1] = H[1, 0] = wz1.sum()
        H[0, 2] = H[2, 0] = wz2.sum()
        H[0, 3] = H[3, 0] = wz12.sum()
        H[1, 1] = np.dot(wz1, z1) + ridge
        H[1, 2] = H[2, 1] = np.dot(wz1, z2)
        H[1, 3] = H[3, 1] = np.dot(wz1, z12)
        H[2, 2] = np.dot(wz2, z2) + ridge
        H[2, 3] = H[3, 2] = np.dot(wz2, z12)
        H[3, 3] = np.dot(wz12, z12) + ridge

        step = np.linalg.solve(H, g)
        beta += step
        if float(np.max(np.abs(step))) < tol:
            break

    eta = np.clip(beta[0] + beta[1] * z1 + beta[2] * z2 + beta[3] * z12, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-12)
    wz1 = w * z1
    wz2 = w * z2
    wz12 = w * z12
    H[0, 0] = w.sum() + ridge
    H[0, 1] = H[1, 0] = wz1.sum()
    H[0, 2] = H[2, 0] = wz2.sum()
    H[0, 3] = H[3, 0] = wz12.sum()
    H[1, 1] = np.dot(wz1, z1) + ridge
    H[1, 2] = H[2, 1] = np.dot(wz1, z2)
    H[1, 3] = H[3, 1] = np.dot(wz1, z12)
    H[2, 2] = np.dot(wz2, z2) + ridge
    H[2, 3] = H[3, 2] = np.dot(wz2, z12)
    H[3, 3] = np.dot(wz12, z12) + ridge
    cov = np.linalg.inv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    ll = bernoulli_ll(y, p)
    return beta, p, ll, se


def fit_logistic_cols_fast(
    cols: list[np.ndarray], y: np.ndarray, beta_init: np.ndarray | None = None, max_iter: int = 12, tol: float = 1e-7
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Fast exact IRLS for small column list [1, c1, c2, ...]."""
    k = len(cols)
    beta = np.zeros(k, dtype=np.float64) if beta_init is None else beta_init.copy()
    if beta_init is None:
        p0 = float(y.mean())
        beta[0] = math.log(p0 / (1.0 - p0))
    ridge = 1e-10
    H = np.empty((k, k), dtype=np.float64)
    g = np.empty(k, dtype=np.float64)

    for _ in range(max_iter):
        eta = np.full(len(y), beta[0], dtype=np.float64)
        for j in range(1, k):
            eta += beta[j] * cols[j]
        eta = np.clip(eta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        r = y - p

        g[0] = r.sum() - ridge * beta[0]
        for j in range(1, k):
            g[j] = np.dot(cols[j], r) - ridge * beta[j]

        H[0, 0] = w.sum() + ridge
        wcols = [w] + [w * cols[j] for j in range(1, k)]
        for j in range(1, k):
            H[0, j] = H[j, 0] = wcols[j].sum()
        for i in range(1, k):
            H[i, i] = np.dot(wcols[i], cols[i]) + ridge
            for j in range(i + 1, k):
                H[i, j] = H[j, i] = np.dot(wcols[i], cols[j])

        step = np.linalg.solve(H, g)
        beta += step
        if float(np.max(np.abs(step))) < tol:
            break

    eta = np.full(len(y), beta[0], dtype=np.float64)
    for j in range(1, k):
        eta += beta[j] * cols[j]
    eta = np.clip(eta, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-12)
    wcols = [w] + [w * cols[j] for j in range(1, k)]
    H[0, 0] = w.sum() + ridge
    for j in range(1, k):
        H[0, j] = H[j, 0] = wcols[j].sum()
    for i in range(1, k):
        H[i, i] = np.dot(wcols[i], cols[i]) + ridge
        for j in range(i + 1, k):
            H[i, j] = H[j, i] = np.dot(wcols[i], cols[j])
    cov = np.linalg.inv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    ll = bernoulli_ll(y, p)
    return beta, p, ll, se


def cramers_v_and_chi2(s1: pd.Series, s2: pd.Series) -> dict:
    ct = pd.crosstab(s1, s2)
    chi2_stat, p_val, dof, expected = stats.chi2_contingency(ct, correction=False)
    log10_p = float(stats.chi2.logsf(chi2_stat, dof) / np.log(10)) if dof > 0 else 0.0
    n = int(ct.values.sum())
    r, c = ct.shape
    min_dim = min(r, c) - 1
    v = math.sqrt(chi2_stat / (n * min_dim)) if min_dim > 0 and n > 0 else 0.0
    # Bias-corrected Cramér's V (Bergsma 2013)
    phi2 = chi2_stat / n
    phi2corr = max(0.0, phi2 - ((c - 1) * (r - 1)) / max(n - 1, 1))
    rcorr = r - ((r - 1) ** 2) / max(n - 1, 1)
    ccorr = c - ((c - 1) ** 2) / max(n - 1, 1)
    denom = min(ccorr - 1, rcorr - 1)
    v_corr = math.sqrt(phi2corr / denom) if denom > 0 else 0.0

    # Conditional entropy / Theil's U (uncertainty coefficient)
    mi_nats = float(mutual_info_score(s1, s2))
    p1 = s1.value_counts(normalize=True).to_numpy()
    p2 = s2.value_counts(normalize=True).to_numpy()
    h1 = float(-np.sum(p1 * np.log(np.maximum(p1, 1e-15))))
    h2 = float(-np.sum(p2 * np.log(np.maximum(p2, 1e-15))))
    u_2_given_1 = mi_nats / h2 if h2 > 0 else 0.0  # how much s1 explains s2
    u_1_given_2 = mi_nats / h1 if h1 > 0 else 0.0  # how much s2 explains s1

    return {
        "chi2_stat": float(chi2_stat),
        "dof": int(dof),
        "p_value": float(p_val),
        "log10_p_value": log10_p,
        "cramers_v": float(v),
        "cramers_v_bias_corrected": float(v_corr),
        "mi_nats": mi_nats,
        "theils_u_col_given_row": float(u_2_given_1),
        "theils_u_row_given_col": float(u_1_given_2),
        "n_cells": int(r * c),
        "n_occupied_cells": int((ct.values > 0).sum()),
        "n_expected_lt_5": int((expected < 5).sum()),
    }


def correlation_ratio_anova(x: np.ndarray, codes: np.ndarray, k_levels: int) -> dict:
    """Exact Correlation Ratio (eta), eta^2, and one-way ANOVA F-test."""
    n = len(x)
    mu = float(np.mean(x))
    n_k = np.bincount(codes, minlength=k_levels).astype(np.float64)
    sum_k = np.bincount(codes, weights=x, minlength=k_levels)
    mean_k = np.divide(sum_k, n_k, out=np.full_like(sum_k, mu), where=n_k > 0)

    ss_between = float(np.sum(n_k * (mean_k - mu) ** 2))
    ss_total = float(np.sum((x - mu) ** 2))
    ss_within = max(ss_total - ss_between, 0.0)
    eta2 = ss_between / ss_total if ss_total > 0 else 0.0
    eta = math.sqrt(max(eta2, 0.0))

    df_between = k_levels - 1
    df_within = n - k_levels
    ms_between = ss_between / df_between if df_between > 0 else 0.0
    ms_within = ss_within / df_within if df_within > 0 else 0.0
    f_stat = ms_between / ms_within if ms_within > 0 else np.inf
    p_val = float(stats.f.sf(f_stat, df_between, df_within))
    log10_p = float(stats.f.logsf(f_stat, df_between, df_within) / np.log(10))
    return {
        "eta": eta,
        "eta_sq": eta2,
        "f_stat": float(f_stat),
        "df_between": int(df_between),
        "df_within": int(df_within),
        "p_value": p_val,
        "log10_p_value": log10_p,
    }


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.95996398454) -> tuple[np.ndarray, np.ndarray]:
    p = k / np.maximum(n, 1)
    denom = 1.0 + z * z / np.maximum(n, 1)
    center = (p + z * z / (2 * np.maximum(n, 1))) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * np.maximum(n, 1))) / np.maximum(n, 1)) / denom
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def label_strength_r(val: float) -> str:
    a = abs(val)
    if a >= 0.50:
        return "강함(|val|≥0.50)"
    if a >= 0.30:
        return "중간(|val|≥0.30)"
    if a >= 0.10:
        return "약함(|val|≥0.10)"
    if a >= 0.03:
        return "매우 약함(|val|≥0.03)"
    return "거의 없음(|val|<0.03)"


def label_strength_d(val: float) -> str:
    a = abs(val)
    if a >= 0.80:
        return "큼(|d|≥0.80)"
    if a >= 0.50:
        return "중간(|d|≥0.50)"
    if a >= 0.20:
        return "작음(|d|≥0.20)"
    if a >= 0.05:
        return "매우 작음(|d|≥0.05)"
    return "무시할 수준(|d|<0.05)"


def label_strength_v(val: float, min_df_dim: int = 1) -> str:
    # Cohen (1988) guideline adapted simply with general magnitude
    if val >= 0.30:
        return "강함(V≥0.30)"
    if val >= 0.15:
        return "중간(V≥0.15)"
    if val >= 0.05:
        return "약함(V≥0.05)"
    if val >= 0.01:
        return "매우 약함(V≥0.01)"
    return "거의 없음(V<0.01)"


def label_strength_eta(val: float) -> str:
    if val >= 0.50:
        return "강함(η≥0.50)"
    if val >= 0.30:
        return "중간(η≥0.30)"
    if val >= 0.10:
        return "약함(η≥0.10)"
    if val >= 0.03:
        return "매우 약함(η≥0.03)"
    return "거의 없음(η<0.03)"


def label_strength_llr_delta_auc(delta_auc: float, g_stat: float, fdr_q: float) -> str:
    if fdr_q >= 0.05:
        return "통계적 비유의(FDR≥0.05)"
    if delta_auc >= 0.005 or g_stat >= 2000:
        return "강한 후보(ΔAUC≥0.005 또는 G≥2000)"
    if delta_auc >= 0.001 or g_stat >= 500:
        return "중간 후보(ΔAUC≥0.001 또는 G≥500)"
    if delta_auc >= 0.0002 or g_stat >= 50:
        return "약한 후보(ΔAUC≥0.0002 또는 G≥50)"
    return "미미(유의하나 효과 극소)"


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    print(f"[Mission B] Loading train.csv from {TRAIN_PATH} ...", flush=True)
    df = pd.read_csv(TRAIN_PATH)
    n_rows, n_cols = df.shape
    assert n_rows == 699689 and n_cols == 29, f"Unexpected shape: {df.shape}"

    num_cols = [c for c in df.columns if c not in [ID_COL, TARGET_COL] + CAT_COLS]
    assert len(num_cols) == 20, f"Expected 20 numeric cols, got {len(num_cols)}"
    assert len(CAT_COLS) == 7, f"Expected 7 categorical/bool cols, got {len(CAT_COLS)}"

    # Convert bool column to clean string representation for categorical processing
    for bc in BOOL_COLS:
        df[bc] = df[bc].map({True: "True", False: "False"}).astype(str)
    for cc in CAT_COLS_RAW:
        df[cc] = df[cc].astype(str)

    y = (df[TARGET_COL] == "Yes").to_numpy(dtype=np.float64)
    y_int = y.astype(np.int8)
    base_rate = float(y.mean())
    n_pos = int(y.sum())
    n_neg = int(n_rows - n_pos)
    print(f"[Mission B] Loaded N={n_rows:,}, Pos={n_pos:,} ({base_rate:.4%}), Neg={n_neg:,}", flush=True)

    # -----------------------------------------------------------------------
    # 0. ID Leakage Reference Check (excluded from feature candidates)
    # -----------------------------------------------------------------------
    id_vals = df[ID_COL].to_numpy(dtype=np.float64)
    id_r, id_rp = stats.pearsonr(id_vals, y)
    id_rho, id_rhop = stats.spearmanr(id_vals, y)
    id_auc = exact_roc_auc(y, id_vals)
    id_deciles = pd.qcut(df[ID_COL], q=10, labels=False)
    id_dec_rates = df.groupby(id_deciles)[TARGET_COL].apply(lambda s: (s == "Yes").mean())
    id_check = {
        "n_unique": int(df[ID_COL].nunique()),
        "min_id": int(df[ID_COL].min()),
        "max_id": int(df[ID_COL].max()),
        "pearson_r": float(id_r),
        "pearson_p": float(id_rp),
        "spearman_rho": float(id_rho),
        "spearman_p": float(id_rhop),
        "roc_auc": float(id_auc),
        "decile_rate_min": float(id_dec_rates.min()),
        "decile_rate_max": float(id_dec_rates.max()),
        "decile_rate_range": float(id_dec_rates.max() - id_dec_rates.min()),
        "decile_rates": [round(float(v), 6) for v in id_dec_rates.to_list()],
    }
    print(f"[0] ID check: r={id_r:.6f} (p={id_rp:.4f}), rho={id_rho:.6f}, AUC={id_auc:.6f}, decile range={id_check['decile_rate_range']:.5f}", flush=True)

    # Precompute standardized numeric matrix and categorical integer codes
    X_num = df[num_cols].to_numpy(dtype=np.float64)
    num_means = X_num.mean(axis=0)
    num_stds = X_num.std(axis=0, ddof=0)
    Z_num = (X_num - num_means) / np.where(num_stds == 0, 1.0, num_stds)
    z_dict = {c: Z_num[:, i].copy() for i, c in enumerate(num_cols)}
    x_dict = {c: X_num[:, i].copy() for i, c in enumerate(num_cols)}

    cat_codes: dict[str, np.ndarray] = {}
    cat_labels: dict[str, list[str]] = {}
    for c in CAT_COLS:
        cat_ser = pd.Categorical(df[c])
        cat_codes[c] = cat_ser.codes.astype(np.int32)
        cat_labels[c] = [str(v) for v in cat_ser.categories]

    # -----------------------------------------------------------------------
    # 1. Univariate Feature <-> Target Analysis
    # -----------------------------------------------------------------------
    t1 = time.time()
    print("[1] Running Univariate Feature <-> Target analysis ...", flush=True)

    # Stratified sample for kNN Mutual Information (numeric continuous)
    rng = np.random.default_rng(SEED)
    idx_pos = np.flatnonzero(y_int == 1)
    idx_neg = np.flatnonzero(y_int == 0)
    n_s_pos = int(round(MI_SAMPLE_SIZE * base_rate))
    n_s_neg = MI_SAMPLE_SIZE - n_s_pos
    sample_idx = np.concatenate([
        rng.choice(idx_pos, size=n_s_pos, replace=False),
        rng.choice(idx_neg, size=n_s_neg, replace=False),
    ])
    rng.shuffle(sample_idx)
    y_mi_sample = y_int[sample_idx]
    X_mi_sample = X_num[sample_idx]
    discrete_mask = np.array([df[c].nunique() <= 20 for c in num_cols], dtype=bool)
    mi_num_sampled = mutual_info_classif(
        X_mi_sample,
        y_mi_sample,
        discrete_features=discrete_mask,
        n_neighbors=MI_N_NEIGHBORS,
        random_state=SEED,
    )

    univ_rows = []
    mask_pos = y_int == 1
    mask_neg = y_int == 0

    for i, c in enumerate(num_cols):
        xv = x_dict[c]
        x1 = xv[mask_pos]
        x0 = xv[mask_neg]
        m1, m0 = float(x1.mean()), float(x0.mean())
        med1, med0 = float(np.median(x1)), float(np.median(x0))
        s1, s0 = float(x1.std(ddof=1)), float(x0.std(ddof=1))
        pooled_s = math.sqrt(((n_pos - 1) * s1 * s1 + (n_neg - 1) * s0 * s0) / (n_pos + n_neg - 2))
        cohen_d = (m1 - m0) / pooled_s if pooled_s > 0 else 0.0

        t_stat, t_p = stats.ttest_ind(x1, x0, equal_var=False)
        t_df_num = (s1**2 / n_pos + s0**2 / n_neg) ** 2
        t_df_den = ((s1**2 / n_pos) ** 2 / (n_pos - 1)) + ((s0**2 / n_neg) ** 2 / (n_neg - 1))
        t_df = t_df_num / t_df_den if t_df_den > 0 else n_rows - 2
        log10_p_t = float((np.log(2.0) + stats.t.logsf(abs(t_stat), t_df)) / np.log(10))

        r_val, r_p = stats.pearsonr(xv, y)
        log10_p_r = float(stats.betai_inv if False else (np.log(2.0) + stats.t.logsf(abs(r_val) * math.sqrt((n_rows - 2) / max(1.0 - r_val * r_val, 1e-30)), n_rows - 2)) / np.log(10))
        rho_val, rho_p = stats.spearmanr(xv, y)
        log10_p_rho = float((np.log(2.0) + stats.t.logsf(abs(rho_val) * math.sqrt((n_rows - 2) / max(1.0 - rho_val * rho_val, 1e-30)), n_rows - 2)) / np.log(10))

        auc_raw = exact_roc_auc(y, xv)
        auc_strength = max(auc_raw, 1.0 - auc_raw)
        direction = "양(+) (값↑ → 퇴사율↑)" if r_val > 0 else ("음(-) (값↑ → 퇴사율↓)" if r_val < 0 else "중립")

        nunique = int(df[c].nunique())
        mi_exact_full = float(mutual_info_score(df[c], y_int)) if nunique <= 50 else np.nan
        mi_method = (
            f"discrete MI on stratified sample N={MI_SAMPLE_SIZE:,} (seed={SEED}); exact full N={n_rows:,} also reported"
            if discrete_mask[i]
            else f"kNN MI (k={MI_N_NEIGHBORS}) on stratified sample N={MI_SAMPLE_SIZE:,} (seed={SEED})"
        )

        univ_rows.append({
            "feature": c,
            "dtype_group": "numeric",
            "n_samples": n_rows,
            "n_unique": nunique,
            "mean_all": float(xv.mean()),
            "std_all": float(xv.std(ddof=1)),
            "min_all": float(xv.min()),
            "max_all": float(xv.max()),
            "mean_stay_0": m0,
            "median_stay_0": med0,
            "std_stay_0": s0,
            "mean_attrition_1": m1,
            "median_attrition_1": med1,
            "std_attrition_1": s1,
            "cohens_d": float(cohen_d),
            "welch_t_stat": float(t_stat),
            "welch_t_p": float(t_p),
            "welch_t_log10_p": log10_p_t,
            "roc_auc_raw": float(auc_raw),
            "roc_auc_strength": float(auc_strength),
            "pearson_r": float(r_val),
            "pearson_p": float(r_p),
            "pearson_log10_p": log10_p_r,
            "spearman_rho": float(rho_val),
            "spearman_p": float(rho_p),
            "spearman_log10_p": log10_p_rho,
            "mi_sampled_nats": float(mi_num_sampled[i]),
            "mi_full_exact_nats": mi_exact_full,
            "mi_method": mi_method,
            "direction": direction,
            "strength_label": label_strength_d(cohen_d),
            # categorical placeholders
            "chi2_stat": np.nan,
            "chi2_dof": np.nan,
            "chi2_p": np.nan,
            "chi2_log10_p": np.nan,
            "cramers_v": np.nan,
            "min_cat": "",
            "min_cat_rate": np.nan,
            "max_cat": "",
            "max_cat_rate": np.nan,
            "rate_gap": np.nan,
            "rate_weighted_std": np.nan,
            "n_small_cats_lt1pct": np.nan,
            "n_small_cats_lt5pct": np.nan,
            "cv5_auc": np.nan,
        })

    # Categorical / Bool features
    cat_breakdown_rows = []
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for c in CAT_COLS:
        s = df[c]
        ct = pd.crosstab(s, y_int)
        chi2_stat, chi2_p, dof, _ = stats.chi2_contingency(ct, correction=False)
        log10_p_chi2 = float(stats.chi2.logsf(chi2_stat, dof) / np.log(10))
        v = math.sqrt(chi2_stat / (n_rows * (min(ct.shape) - 1)))
        mi_exact = float(mutual_info_score(s, y_int))

        grp = df.groupby(c, observed=True)[TARGET_COL].agg(
            count="count",
            n_yes=lambda x: int((x == "Yes").sum()),
        )
        grp["share"] = grp["count"] / n_rows
        grp["attrition_rate"] = grp["n_yes"] / grp["count"]
        ci_lo, ci_hi = wilson_ci(grp["n_yes"].to_numpy(), grp["count"].to_numpy())
        grp["ci95_low"] = ci_lo
        grp["ci95_high"] = ci_hi
        grp["small_lt1pct"] = grp["share"] < 0.01
        grp["small_lt5pct"] = grp["share"] < 0.05
        grp = grp.sort_values("attrition_rate", ascending=False)

        for cat_val, row in grp.iterrows():
            cat_breakdown_rows.append({
                "feature": c,
                "category": str(cat_val),
                "count": int(row["count"]),
                "share_pct": float(row["share"] * 100.0),
                "n_attrition_yes": int(row["n_yes"]),
                "attrition_rate": float(row["attrition_rate"]),
                "ci95_low": float(row["ci95_low"]),
                "ci95_high": float(row["ci95_high"]),
                "small_lt1pct": bool(row["small_lt1pct"]),
                "small_lt5pct": bool(row["small_lt5pct"]),
            })

        min_cat = str(grp["attrition_rate"].idxmin())
        max_cat = str(grp["attrition_rate"].idxmax())
        min_rate = float(grp["attrition_rate"].min())
        max_rate = float(grp["attrition_rate"].max())
        w_std = float(math.sqrt(np.sum(grp["share"] * (grp["attrition_rate"] - base_rate) ** 2)))

        # Leak-free 5-fold CV univariate AUC (smoothed target encoding on train fold only)
        codes = cat_codes[c]
        k_lev = len(cat_labels[c])
        oof_pred = np.empty(n_rows, dtype=np.float64)
        for tr_i, va_i in skf5.split(codes, y_int):
            n_k = np.bincount(codes[tr_i], minlength=k_lev).astype(np.float64)
            y_k = np.bincount(codes[tr_i], weights=y[tr_i], minlength=k_lev)
            rate_k = (y_k + 10.0 * y[tr_i].mean()) / (n_k + 10.0)
            oof_pred[va_i] = rate_k[codes[va_i]]
        cv5_auc = exact_roc_auc(y, oof_pred)

        univ_rows.append({
            "feature": c,
            "dtype_group": "bool_as_categorical" if c in BOOL_COLS else "categorical",
            "n_samples": n_rows,
            "n_unique": int(k_lev),
            "mean_all": np.nan,
            "std_all": np.nan,
            "min_all": np.nan,
            "max_all": np.nan,
            "mean_stay_0": np.nan,
            "median_stay_0": np.nan,
            "std_stay_0": np.nan,
            "mean_attrition_1": np.nan,
            "median_attrition_1": np.nan,
            "std_attrition_1": np.nan,
            "cohens_d": np.nan,
            "welch_t_stat": np.nan,
            "welch_t_p": np.nan,
            "welch_t_log10_p": np.nan,
            "roc_auc_raw": float(cv5_auc),
            "roc_auc_strength": float(cv5_auc),
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "pearson_log10_p": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "spearman_log10_p": np.nan,
            "mi_sampled_nats": np.nan,
            "mi_full_exact_nats": mi_exact,
            "mi_method": f"exact discrete MI on FULL train N={n_rows:,}",
            "direction": f"범주 간 차이 ({max_cat} 최고 {max_rate:.2%} vs {min_cat} 최저 {min_rate:.2%})",
            "strength_label": label_strength_v(v),
            "chi2_stat": float(chi2_stat),
            "chi2_dof": int(dof),
            "chi2_p": float(chi2_p),
            "chi2_log10_p": log10_p_chi2,
            "cramers_v": float(v),
            "min_cat": min_cat,
            "min_cat_rate": min_rate,
            "max_cat": max_cat,
            "max_cat_rate": max_rate,
            "rate_gap": float(max_rate - min_rate),
            "rate_weighted_std": w_std,
            "n_small_cats_lt1pct": int(grp["small_lt1pct"].sum()),
            "n_small_cats_lt5pct": int(grp["small_lt5pct"].sum()),
            "cv5_auc": float(cv5_auc),
        })

    univ_df = pd.DataFrame(univ_rows)
    # Apply BH-FDR across numeric tests (20) and categorical tests (7) and combined primary p (27)
    num_mask = univ_df["dtype_group"] == "numeric"
    cat_mask = ~num_mask
    univ_df["welch_t_fdr_q"] = np.nan
    univ_df.loc[num_mask, "welch_t_fdr_q"] = benjamini_hochberg(univ_df.loc[num_mask, "welch_t_p"].to_numpy())
    univ_df["pearson_fdr_q"] = np.nan
    univ_df.loc[num_mask, "pearson_fdr_q"] = benjamini_hochberg(univ_df.loc[num_mask, "pearson_p"].to_numpy())
    univ_df["spearman_fdr_q"] = np.nan
    univ_df.loc[num_mask, "spearman_fdr_q"] = benjamini_hochberg(univ_df.loc[num_mask, "spearman_p"].to_numpy())
    univ_df["chi2_fdr_q"] = np.nan
    univ_df.loc[cat_mask, "chi2_fdr_q"] = benjamini_hochberg(univ_df.loc[cat_mask, "chi2_p"].to_numpy())

    # Global univariate BH-FDR (27 features: Welch t for numeric, chi2 for categorical)
    primary_p = np.where(num_mask, univ_df["welch_t_p"], univ_df["chi2_p"])
    primary_log10_p = np.where(num_mask, univ_df["welch_t_log10_p"], univ_df["chi2_log10_p"])
    univ_df["primary_fdr_q_27"] = benjamini_hochberg(primary_p)
    univ_df["primary_log10_fdr_q_27"] = benjamini_hochberg_log10(primary_log10_p)

    univ_df = univ_df.sort_values("roc_auc_strength", ascending=False).reset_index(drop=True)
    univ_df.to_csv(OUT_DIR / "univariate_target_stats.csv", index=False, encoding="utf-8-sig")

    cat_bd_df = pd.DataFrame(cat_breakdown_rows)
    cat_bd_df.to_csv(OUT_DIR / "categorical_target_breakdown.csv", index=False, encoding="utf-8-sig")
    print(f"[1] Done in {time.time() - t1:.1f}s. Top 5 by AUC strength: "
          + ", ".join(f"{r.feature}({r.roc_auc_strength:.4f})" for r in univ_df.head(5).itertuples()), flush=True)

    # -----------------------------------------------------------------------
    # 2. Feature <-> Feature Relationships (Full 699,689 rows)
    # -----------------------------------------------------------------------
    t2 = time.time()
    print("[2] Running Feature <-> Feature relationship matrices ...", flush=True)

    # Numeric 20x20 Pearson & Spearman
    pearson_mat = np.corrcoef(Z_num, rowvar=False)
    pearson_df = pd.DataFrame(pearson_mat, index=num_cols, columns=num_cols)
    pearson_df.to_csv(OUT_DIR / "numeric_pearson_matrix.csv", encoding="utf-8-sig")

    # Fast Spearman via rankdata on each column
    R_num = np.empty_like(X_num)
    for j in range(len(num_cols)):
        R_num[:, j] = stats.rankdata(X_num[:, j], method="average")
    spearman_mat = np.corrcoef(R_num, rowvar=False)
    del R_num
    spearman_df = pd.DataFrame(spearman_mat, index=num_cols, columns=num_cols)
    spearman_df.to_csv(OUT_DIR / "numeric_spearman_matrix.csv", encoding="utf-8-sig")

    ff_rows = []
    # Add univariate summary rows to unified feature_relationships.csv
    for r in univ_df.itertuples():
        if r.dtype_group == "numeric":
            ff_rows.append({
                "relation_type": "feature_vs_target_numeric",
                "feature_1": r.feature,
                "feature_2": TARGET_COL,
                "metric_primary_name": "cohens_d",
                "metric_primary_value": r.cohens_d,
                "metric_secondary_name": "roc_auc_strength",
                "metric_secondary_value": r.roc_auc_strength,
                "stat_value": r.welch_t_stat,
                "p_value": r.welch_t_p,
                "log10_p_value": r.welch_t_log10_p,
                "fdr_q_value": r.primary_fdr_q_27,
                "n_samples": n_rows,
                "strength_label": r.strength_label,
                "notes": f"r={r.pearson_r:.4f}, rho={r.spearman_rho:.4f}, MI={r.mi_sampled_nats:.5f} ({r.direction})",
            })
        else:
            ff_rows.append({
                "relation_type": "feature_vs_target_categorical",
                "feature_1": r.feature,
                "feature_2": TARGET_COL,
                "metric_primary_name": "cramers_v",
                "metric_primary_value": r.cramers_v,
                "metric_secondary_name": "rate_gap",
                "metric_secondary_value": r.rate_gap,
                "stat_value": r.chi2_stat,
                "p_value": r.chi2_p,
                "log10_p_value": r.chi2_log10_p,
                "fdr_q_value": r.primary_fdr_q_27,
                "n_samples": n_rows,
                "strength_label": r.strength_label,
                "notes": f"cv5_auc={r.cv5_auc:.4f}, MI={r.mi_full_exact_nats:.5f}, {r.direction}",
            })

    # Numeric x Numeric (190 pairs)
    nn_start = len(ff_rows)
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            rv = float(pearson_mat[i, j])
            rhov = float(spearman_mat[i, j])
            t_r = abs(rv) * math.sqrt((n_rows - 2) / max(1.0 - rv * rv, 1e-30))
            log10_p = float((np.log(2.0) + stats.t.logsf(t_r, n_rows - 2)) / np.log(10))
            p_val = float(2.0 * stats.t.sf(t_r, n_rows - 2))
            ff_rows.append({
                "relation_type": "numeric_vs_numeric",
                "feature_1": num_cols[i],
                "feature_2": num_cols[j],
                "metric_primary_name": "pearson_r",
                "metric_primary_value": rv,
                "metric_secondary_name": "spearman_rho",
                "metric_secondary_value": rhov,
                "stat_value": float(t_r),
                "p_value": p_val,
                "log10_p_value": log10_p,
                "fdr_q_value": np.nan,
                "n_samples": n_rows,
                "strength_label": label_strength_r(max(abs(rv), abs(rhov))),
                "notes": f"|rho|-|r|={abs(rhov)-abs(rv):+.4f}",
            })
    nn_end = len(ff_rows)
    nn_q = benjamini_hochberg(np.array([ff_rows[k]["p_value"] for k in range(nn_start, nn_end)]))
    for k, qv in enumerate(nn_q):
        ff_rows[nn_start + k]["fdr_q_value"] = float(qv)

    # Categorical x Categorical (7x7 matrix, 21 unique pairs)
    cc_mat = np.eye(len(CAT_COLS), dtype=np.float64)
    cc_start = len(ff_rows)
    cc_pair_stats: dict[tuple[str, str], dict] = {}
    for i in range(len(CAT_COLS)):
        for j in range(i + 1, len(CAT_COLS)):
            c1, c2 = CAT_COLS[i], CAT_COLS[j]
            res = cramers_v_and_chi2(df[c1], df[c2])
            cc_mat[i, j] = cc_mat[j, i] = res["cramers_v"]
            cc_pair_stats[(c1, c2)] = res
            note = (
                f"dof={res['dof']}, V_corr={res['cramers_v_bias_corrected']:.4f}, "
                f"U({c2}|{c1})={res['theils_u_col_given_row']:.4f}, "
                f"U({c1}|{c2})={res['theils_u_row_given_col']:.4f}, "
                f"occ={res['n_occupied_cells']}/{res['n_cells']}"
            )
            ff_rows.append({
                "relation_type": "categorical_vs_categorical",
                "feature_1": c1,
                "feature_2": c2,
                "metric_primary_name": "cramers_v",
                "metric_primary_value": res["cramers_v"],
                "metric_secondary_name": "cramers_v_bias_corrected",
                "metric_secondary_value": res["cramers_v_bias_corrected"],
                "stat_value": res["chi2_stat"],
                "p_value": res["p_value"],
                "log10_p_value": res["log10_p_value"],
                "fdr_q_value": np.nan,
                "n_samples": n_rows,
                "strength_label": label_strength_v(res["cramers_v"]),
                "notes": note,
            })
    cc_end = len(ff_rows)
    cc_q = benjamini_hochberg(np.array([ff_rows[k]["p_value"] for k in range(cc_start, cc_end)]))
    for k, qv in enumerate(cc_q):
        ff_rows[cc_start + k]["fdr_q_value"] = float(qv)

    cc_df = pd.DataFrame(cc_mat, index=CAT_COLS, columns=CAT_COLS)
    cc_df.to_csv(OUT_DIR / "cat_cat_cramers_v_matrix.csv", encoding="utf-8-sig")

    # Numeric x Categorical (20x7 eta matrix, 140 pairs)
    eta_mat = np.zeros((len(num_cols), len(CAT_COLS)), dtype=np.float64)
    nc_start = len(ff_rows)
    nc_pair_stats: dict[tuple[str, str], dict] = {}
    for i, nc in enumerate(num_cols):
        xv = x_dict[nc]
        for j, cc in enumerate(CAT_COLS):
            res = correlation_ratio_anova(xv, cat_codes[cc], len(cat_labels[cc]))
            eta_mat[i, j] = res["eta"]
            nc_pair_stats[(nc, cc)] = res
            ff_rows.append({
                "relation_type": "numeric_vs_categorical",
                "feature_1": nc,
                "feature_2": cc,
                "metric_primary_name": "eta",
                "metric_primary_value": res["eta"],
                "metric_secondary_name": "eta_sq",
                "metric_secondary_value": res["eta_sq"],
                "stat_value": res["f_stat"],
                "p_value": res["p_value"],
                "log10_p_value": res["log10_p_value"],
                "fdr_q_value": np.nan,
                "n_samples": n_rows,
                "strength_label": label_strength_eta(res["eta"]),
                "notes": f"ANOVA F({res['df_between']}, {res['df_within']})",
            })
    nc_end = len(ff_rows)
    nc_q = benjamini_hochberg(np.array([ff_rows[k]["p_value"] for k in range(nc_start, nc_end)]))
    for k, qv in enumerate(nc_q):
        ff_rows[nc_start + k]["fdr_q_value"] = float(qv)

    eta_df = pd.DataFrame(eta_mat, index=num_cols, columns=CAT_COLS)
    eta_df.to_csv(OUT_DIR / "num_cat_eta_matrix.csv", encoding="utf-8-sig")

    feat_rel_df = pd.DataFrame(ff_rows)
    feat_rel_df.to_csv(OUT_DIR / "feature_relationships.csv", index=False, encoding="utf-8-sig")
    print(f"[2] Done in {time.time() - t2:.1f}s. Saved {len(feat_rel_df)} rows to feature_relationships.csv", flush=True)

    # -----------------------------------------------------------------------
    # 3. Nonlinear Relationship Exploration (Full 699,689 rows, 20 numeric)
    # -----------------------------------------------------------------------
    t3 = time.time()
    print("[3] Running Nonlinear Relationship analysis (20 numeric) ...", flush=True)

    nl_rows = []
    nl_bin_rows = []
    nl_cache = {}
    ones = np.ones(n_rows, dtype=np.float64)

    for i, c in enumerate(num_cols):
        xv = x_dict[c]
        zv = z_dict[c]
        nunique = int(df[c].nunique())

        # Linear logistic model: 1 + z
        beta_lin, p_lin, ll_lin, _ = fit_logistic_cols_fast([ones, zv], y)
        auc_lin = exact_roc_auc(y, p_lin)
        logloss_lin = -ll_lin / n_rows

        # Quadratic logistic model: 1 + z + z^2
        z2 = zv * zv
        beta_quad, p_quad, ll_quad, se_quad = fit_logistic_cols_fast([ones, zv, z2], y, beta_init=np.array([beta_lin[0], beta_lin[1], 0.0]))
        auc_quad = exact_roc_auc(y, p_quad)
        logloss_quad = -ll_quad / n_rows
        g_quad = max(0.0, 2.0 * (ll_quad - ll_lin))
        p_g_quad = float(stats.chi2.sf(g_quad, 1))
        log10_p_quad = float(stats.chi2.logsf(g_quad, 1) / np.log(10))

        # Vertex of quadratic in original scale
        if abs(beta_quad[2]) > 1e-10:
            z_vertex = -beta_quad[1] / (2.0 * beta_quad[2])
            x_vertex = float(num_means[i] + z_vertex * num_stds[i])
            vertex_in_range = bool(xv.min() <= x_vertex <= xv.max())
        else:
            x_vertex = np.nan
            vertex_in_range = False

        # Binning: exact unique if nunique <= 12, else 10 quantile bins
        if nunique <= 12:
            bin_type = "exact_unique"
            uniq_vals = np.sort(np.unique(xv))
            bin_codes = np.searchsorted(uniq_vals, xv).astype(np.int32)
            n_bins = len(uniq_vals)
        else:
            bin_type = "quantile_10"
            bser = pd.qcut(xv, q=10, labels=False, duplicates="drop")
            bin_codes = np.asarray(bser, dtype=np.int32)
            n_bins = int(bin_codes.max()) + 1

        # Exact piecewise-constant (binned) MLE log-likelihood & predictions
        b_counts = np.bincount(bin_codes, minlength=n_bins).astype(np.float64)
        b_pos = np.bincount(bin_codes, weights=y, minlength=n_bins)
        b_rate = np.clip(b_pos / np.maximum(b_counts, 1.0), 1e-12, 1.0 - 1e-12)
        p_bin = b_rate[bin_codes]
        ll_bin = bernoulli_ll(y, p_bin)
        auc_bin = exact_roc_auc(y, p_bin)
        logloss_bin = -ll_bin / n_rows
        df_bin = max(n_bins - 2, 1)
        g_bin = max(0.0, 2.0 * (ll_bin - ll_lin))
        p_g_bin = float(stats.chi2.sf(g_bin, df_bin))
        log10_p_bin = float(stats.chi2.logsf(g_bin, df_bin) / np.log(10))

        # Per-bin table
        b_ci_lo, b_ci_hi = wilson_ci(b_pos, b_counts)
        bin_means = []
        for b in range(n_bins):
            bm = bin_codes == b
            x_b = xv[bm]
            b_mean = float(x_b.mean())
            bin_means.append(b_mean)
            nl_bin_rows.append({
                "feature": c,
                "bin_type": bin_type,
                "bin_idx": int(b),
                "x_min": float(x_b.min()),
                "x_max": float(x_b.max()),
                "x_mean": b_mean,
                "count": int(b_counts[b]),
                "n_attrition_yes": int(b_pos[b]),
                "attrition_rate": float(b_rate[b]),
                "ci95_low": float(b_ci_lo[b]),
                "ci95_high": float(b_ci_hi[b]),
                "lin_pred_mean": float(p_lin[bm].mean()),
            })

        # Monotonicity check across ordered bins
        diffs = np.diff(b_rate)
        # Significant direction changes (ignore tiny noise < 0.002)
        sig_signs = np.sign(diffs[np.abs(diffs) >= 0.002])
        n_dir_changes = int(np.sum(sig_signs[1:] != sig_signs[:-1])) if len(sig_signs) > 1 else 0
        rate_range = float(b_rate.max() - b_rate.min())
        rate_var = float(np.var(b_rate))
        rate_w_std = float(math.sqrt(np.sum((b_counts / n_rows) * (b_rate - base_rate) ** 2)))

        # Pearson vs Spearman
        rv = float(stats.pearsonr(xv, y)[0])
        rhov = float(stats.spearmanr(xv, y)[0])
        abs_rho_minus_abs_r = abs(rhov) - abs(rv)
        delta_auc_quad = auc_quad - auc_lin
        delta_auc_bin = auc_bin - auc_lin

        # Pattern classification (strictly statistical)
        if rate_range < 0.015 and auc_bin < 0.52:
            pattern = "거의 무관계(Flat/Weak)"
        elif n_dir_changes >= 2 and delta_auc_bin >= 0.002:
            pattern = "다중 변곡/계단형(Non-monotonic Multi-turn)"
        elif vertex_in_range and g_quad >= 50 and delta_auc_quad >= 0.001:
            if beta_quad[2] > 0:
                pattern = "U자형 비단조(U-shape)"
            else:
                pattern = "역U자형 비단조(Inverted-U)"
        elif n_dir_changes == 1 and rate_range >= 0.03 and delta_auc_bin >= 0.001:
            if b_rate[0] > b_rate[len(b_rate)//2] and b_rate[-1] > b_rate[len(b_rate)//2]:
                pattern = "U자형 비단조(U-shape)"
            elif b_rate[0] < b_rate[len(b_rate)//2] and b_rate[-1] < b_rate[len(b_rate)//2]:
                pattern = "역U자형 비단조(Inverted-U)"
            else:
                pattern = "약한 비단조/굴곡(Mild Non-monotonic)"
        elif g_bin >= 50 and (delta_auc_bin >= 0.001 or abs(abs_rho_minus_abs_r) >= 0.015):
            pattern = "단조 비선형/임계형(Monotonic Nonlinear/Threshold)"
        else:
            pattern = "선형 근사(Linear/Near-linear)"

        nl_rows.append({
            "feature": c,
            "n_samples": n_rows,
            "n_unique": nunique,
            "bin_type": bin_type,
            "n_bins": n_bins,
            "pearson_r": rv,
            "spearman_rho": rhov,
            "abs_rho_minus_abs_r": float(abs_rho_minus_abs_r),
            "bin_rate_min": float(b_rate.min()),
            "bin_rate_max": float(b_rate.max()),
            "bin_rate_range": rate_range,
            "bin_rate_var": rate_var,
            "bin_rate_weighted_std": rate_w_std,
            "n_sig_direction_changes": n_dir_changes,
            "auc_linear": float(auc_lin),
            "auc_quadratic": float(auc_quad),
            "auc_binned": float(auc_bin),
            "delta_auc_quad": float(delta_auc_quad),
            "delta_auc_bin": float(delta_auc_bin),
            "logloss_linear": float(logloss_lin),
            "logloss_quadratic": float(logloss_quad),
            "logloss_binned": float(logloss_bin),
            "delta_logloss_quad": float(logloss_quad - logloss_lin),
            "delta_logloss_bin": float(logloss_bin - logloss_lin),
            "quad_beta2": float(beta_quad[2]),
            "quad_beta2_se": float(se_quad[2]),
            "quad_vertex_x": x_vertex,
            "quad_vertex_in_range": vertex_in_range,
            "g_quad": float(g_quad),
            "p_quad": p_g_quad,
            "log10_p_quad": log10_p_quad,
            "g_bin_vs_lin": float(g_bin),
            "df_bin": int(df_bin),
            "p_bin_vs_lin": p_g_bin,
            "log10_p_bin_vs_lin": log10_p_bin,
            "pattern_class": pattern,
        })

        nl_cache[c] = {
            "x_means": np.array(bin_means),
            "rates": b_rate,
            "ci_lo": b_ci_lo,
            "ci_hi": b_ci_hi,
            "counts": b_counts,
            "lin_probs": np.array([float(p_lin[bin_codes == b].mean()) for b in range(n_bins)]),
            "beta_lin": beta_lin,
        }

    nl_df = pd.DataFrame(nl_rows)
    nl_df["fdr_q_quad"] = benjamini_hochberg(nl_df["p_quad"].to_numpy())
    nl_df["fdr_q_bin_vs_lin"] = benjamini_hochberg(nl_df["p_bin_vs_lin"].to_numpy())
    nl_df["log10_fdr_q_bin"] = benjamini_hochberg_log10(nl_df["log10_p_bin_vs_lin"].to_numpy())
    nl_df = nl_df.sort_values(["delta_auc_bin", "g_bin_vs_lin"], ascending=[False, False]).reset_index(drop=True)
    nl_df.to_csv(OUT_DIR / "nonlinear_analysis.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(nl_bin_rows).to_csv(OUT_DIR / "nonlinear_bins.csv", index=False, encoding="utf-8-sig")
    print(f"[3] Done in {time.time() - t3:.1f}s. Top nonlinear: "
          + ", ".join(f"{r.feature}(ΔAUC={r.delta_auc_bin:.5f}, {r.pattern_class})" for r in nl_df.head(5).itertuples()), flush=True)

    # -----------------------------------------------------------------------
    # 4. Interaction Candidate Screening (FULL 699,689 rows!)
    # -----------------------------------------------------------------------
    t4 = time.time()
    print("[4] Running Interaction Candidate Screening on FULL 699,689 rows ...", flush=True)
    int_rows = []
    grid_rows = []

    # Helper to compute 3x3 tertile/unique grid DiD for num x num
    def compute_3x3_grid(c1: str, c2: str) -> dict:
        x1, x2 = x_dict[c1], x_dict[c2]
        def tertile_labels(x):
            u = np.sort(np.unique(x))
            if len(u) <= 3:
                return np.searchsorted(u, x), [str(v) for v in u]
            q1, q2 = np.quantile(x, [1/3, 2/3])
            if q1 == q2:
                med = np.median(x)
                return (x > med).astype(int), [f"≤{med:g}", f">{med:g}"]
            codes = np.where(x <= q1, 0, np.where(x <= q2, 1, 2))
            return codes, [f"하(≤{q1:g})", f"중({q1:g}~{q2:g})", f"상(>{q2:g})"]
        g1, l1 = tertile_labels(x1)
        g2, l2 = tertile_labels(x2)
        k1, k2 = len(l1), len(l2)
        rates = np.full((k1, k2), np.nan)
        counts = np.zeros((k1, k2), dtype=int)
        for a in range(k1):
            for b in range(k2):
                m = (g1 == a) & (g2 == b)
                cnt = int(m.sum())
                counts[a, b] = cnt
                if cnt > 0:
                    rates[a, b] = float(y[m].mean())
        did = float((rates[-1, -1] - rates[-1, 0]) - (rates[0, -1] - rates[0, 0]))
        return {
            "l1": l1, "l2": l2, "rates": rates, "counts": counts, "did": did,
        }

    # 4A. Num x Num (190 pairs) — base + interaction + quadratic-controlled sensitivity
    print("  [4A] Screening 190 num×num pairs (base, interaction, quad-controlled) ...", flush=True)
    t4a = time.time()
    n_nn_pairs = len(num_cols) * (len(num_cols) - 1) // 2
    pair_idx = 0
    for i in range(len(num_cols)):
        c1 = num_cols[i]
        z1 = z_dict[c1]
        z1_sq = z1 * z1
        for j in range(i + 1, len(num_cols)):
            c2 = num_cols[j]
            z2 = z_dict[c2]
            z2_sq = z2 * z2
            z12 = z1 * z2
            pair_idx += 1

            # Base: 1 + z1 + z2
            b_base, p_base, ll_base, _ = fit_logistic_cols_fast([ones, z1, z2], y)
            # Int: 1 + z1 + z2 + z1*z2
            b_int, p_int, ll_int, se_int = fit_logistic_4col_fast(z1, z2, z12, y)

            g_int = max(0.0, 2.0 * (ll_int - ll_base))
            p_g = float(stats.chi2.sf(g_int, 1))
            log10_p_g = float(stats.chi2.logsf(g_int, 1) / np.log(10))

            # Quadratic-controlled sensitivity: (1+z1+z2+z1^2+z2^2) vs (+ z1*z2)
            b_qb, p_qb, ll_qb, _ = fit_logistic_cols_fast([ones, z1, z2, z1_sq, z2_sq], y)
            b_qi, p_qi, ll_qi, se_qi = fit_logistic_cols_fast(
                [ones, z1, z2, z1_sq, z2_sq, z12], y,
                beta_init=np.array([b_qb[0], b_qb[1], b_qb[2], b_qb[3], b_qb[4], 0.0]),
            )
            g_qctrl = max(0.0, 2.0 * (ll_qi - ll_qb))
            p_qctrl = float(stats.chi2.sf(g_qctrl, 1))
            log10_p_qctrl = float(stats.chi2.logsf(g_qctrl, 1) / np.log(10))

            # Compute exact AUCs for pairs where either G is non-trivial OR always?
            # Let's compute exact AUC for ALL 190 pairs for complete transparency!
            auc_base = exact_roc_auc(y, p_base)
            auc_int = exact_roc_auc(y, p_int)
            auc_qb = exact_roc_auc(y, p_qb)
            auc_qi = exact_roc_auc(y, p_qi)

            rv = float(pearson_mat[i, j])
            abs_r = abs(rv)
            redundancy = (
                "높음(|r|≥0.50, 이차항 혼동 주의)" if abs_r >= 0.50
                else ("중간(0.30≤|r|<0.50)" if abs_r >= 0.30 else "낮음(|r|<0.30)")
            )

            int_rows.append({
                "candidate_id": f"NN_{pair_idx:03d}",
                "interaction_type": "num_x_num",
                "feature_1": c1,
                "feature_2": c2,
                "measurement_method": "Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689",
                "n_samples": n_rows,
                "llr_g_stat": float(g_int),
                "df": 1,
                "p_value": p_g,
                "log10_p_value": log10_p_g,
                "fdr_q_within_type": np.nan,
                "fdr_q_global": np.nan,
                "base_auc": float(auc_base),
                "int_auc": float(auc_int),
                "delta_auc": float(auc_int - auc_base),
                "base_logloss": float(-ll_base / n_rows),
                "int_logloss": float(-ll_int / n_rows),
                "delta_logloss": float(-(ll_int - ll_base) / n_rows),
                "quad_ctrl_g_stat": float(g_qctrl),
                "quad_ctrl_p_value": p_qctrl,
                "quad_ctrl_log10_p": log10_p_qctrl,
                "quad_ctrl_fdr_q": np.nan,
                "quad_ctrl_delta_auc": float(auc_qi - auc_qb),
                "quad_ctrl_beta_int": float(b_qi[5]),
                "quad_ctrl_beta_se": float(se_qi[5]),
                "pair_association_metric": "pearson_r",
                "pair_association_value": rv,
                "effect_beta_or_did": float(b_int[3]),
                "effect_se": float(se_int[3]),
                "effect_metric_name": "beta_int(z1*z2)_log_odds",
                "redundancy_risk": redundancy,
                "n_sparse_cells": 0,
            })
            if pair_idx % 50 == 0 or pair_idx == n_nn_pairs:
                print(f"    num×num progress: {pair_idx}/{n_nn_pairs} ({time.time()-t4a:.1f}s)", flush=True)

    # 4B. Num x Cat (140 pairs)
    print("  [4B] Screening 140 num×cat pairs (exact shared vs varying slope MLE) ...", flush=True)
    t4b = time.time()
    nc_idx = 0
    for i, nc in enumerate(num_cols):
        zv = z_dict[nc]
        for j, cc in enumerate(CAT_COLS):
            nc_idx += 1
            codes = cat_codes[cc]
            k_lev = len(cat_labels[cc])
            df_int = k_lev - 1

            _, b_shared, p_base, ll_base = fit_logistic_cat_shared_slope(codes, k_lev, zv, y)
            _, b_vary, p_int, ll_int = fit_logistic_cat_varying_slope(codes, k_lev, zv, y)
            g_int = max(0.0, 2.0 * (ll_int - ll_base))
            p_g = float(stats.chi2.sf(g_int, df_int))
            log10_p_g = float(stats.chi2.logsf(g_int, df_int) / np.log(10))
            auc_base = exact_roc_auc(y, p_base)
            auc_int = exact_roc_auc(y, p_int)

            eta_val = float(eta_mat[i, j])
            slope_range = float(b_vary.max() - b_vary.min())
            redundancy = (
                "높음(η≥0.50)" if eta_val >= 0.50
                else ("중간(0.30≤η<0.50)" if eta_val >= 0.30 else "낮음(η<0.30)")
            )
            cat_counts = np.bincount(codes, minlength=k_lev)
            n_sparse = int((cat_counts < 5000).sum())

            int_rows.append({
                "candidate_id": f"NC_{nc_idx:03d}",
                "interaction_type": "num_x_cat",
                "feature_1": nc,
                "feature_2": cc,
                "measurement_method": "Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689",
                "n_samples": n_rows,
                "llr_g_stat": float(g_int),
                "df": int(df_int),
                "p_value": p_g,
                "log10_p_value": log10_p_g,
                "fdr_q_within_type": np.nan,
                "fdr_q_global": np.nan,
                "base_auc": float(auc_base),
                "int_auc": float(auc_int),
                "delta_auc": float(auc_int - auc_base),
                "base_logloss": float(-ll_base / n_rows),
                "int_logloss": float(-ll_int / n_rows),
                "delta_logloss": float(-(ll_int - ll_base) / n_rows),
                "quad_ctrl_g_stat": np.nan,
                "quad_ctrl_p_value": np.nan,
                "quad_ctrl_log10_p": np.nan,
                "quad_ctrl_fdr_q": np.nan,
                "quad_ctrl_delta_auc": np.nan,
                "quad_ctrl_beta_int": np.nan,
                "quad_ctrl_beta_se": np.nan,
                "pair_association_metric": "eta",
                "pair_association_value": eta_val,
                "effect_beta_or_did": slope_range,
                "effect_se": np.nan,
                "effect_metric_name": "slope_range_across_cats(log_odds)",
                "redundancy_risk": redundancy,
                "n_sparse_cells": n_sparse,
            })
    print(f"    num×cat done in {time.time()-t4b:.1f}s", flush=True)

    # 4C. Cat x Cat (21 pairs) — exact sufficient-statistic aggregated binomial MLE!
    print("  [4C] Screening 21 cat×cat pairs (exact aggregated binomial MLE) ...", flush=True)
    t4c = time.time()
    cc_idx = 0
    for i in range(len(CAT_COLS)):
        c1 = CAT_COLS[i]
        codes1 = cat_codes[c1]
        k1 = len(cat_labels[c1])
        for j in range(i + 1, len(CAT_COLS)):
            c2 = CAT_COLS[j]
            codes2 = cat_codes[c2]
            k2 = len(cat_labels[c2])
            cc_idx += 1

            cell_id = codes1 * k2 + codes2
            n_cells_total = k1 * k2
            n_cnt = np.bincount(cell_id, minlength=n_cells_total).astype(np.float64)
            y_cnt = np.bincount(cell_id, weights=y, minlength=n_cells_total)
            occ = n_cnt > 0
            occ_ids = np.flatnonzero(occ)
            n_occ = len(occ_ids)
            a_idx = occ_ids // k2
            b_idx = occ_ids % k2
            n_o = n_cnt[occ]
            y_o = y_cnt[occ]

            # Build main-effects design matrix [1, one_hot(c1)[1:], one_hot(c2)[1:]]
            cols_d = [np.ones((n_occ, 1), dtype=np.float64)]
            if k1 > 1:
                d1 = np.zeros((n_occ, k1 - 1), dtype=np.float64)
                m1 = a_idx > 0
                d1[m1, a_idx[m1] - 1] = 1.0
                cols_d.append(d1)
            if k2 > 1:
                d2 = np.zeros((n_occ, k2 - 1), dtype=np.float64)
                m2 = b_idx > 0
                d2[m2, b_idx[m2] - 1] = 1.0
                cols_d.append(d2)
            X_main = np.hstack(cols_d)
            rank_main = int(np.linalg.matrix_rank(X_main))
            df_int = max(0, n_occ - rank_main)

            n_sparse = int((n_o < 50).sum())
            v_val = float(cc_mat[i, j])

            if df_int == 0:
                # Structural nesting (e.g., job_role nested within department)
                g_int, p_g, log10_p_g = 0.0, 1.0, 0.0
                auc_base = auc_int = exact_roc_auc(y, (y_cnt / np.maximum(n_cnt, 1.0))[cell_id])
                ll_base = ll_int = float(np.sum(
                    y_o * np.log(np.clip(y_o / n_o, 1e-15, 1.0)) +
                    (n_o - y_o) * np.log(np.clip(1.0 - y_o / n_o, 1e-15, 1.0))
                ))
                max_abs_dev = 0.0
                redundancy = "완전 중첩(Structural Nesting, df=0)"
            else:
                _, p_main_o, ll_base = fit_binomial_logistic_weighted(X_main, n_o, y_o)
                p_sat_o = np.clip(y_o / n_o, 1e-15, 1.0 - 1e-15)
                ll_int = float(np.sum(y_o * np.log(p_sat_o) + (n_o - y_o) * np.log(1.0 - p_sat_o)))
                g_int = max(0.0, 2.0 * (ll_int - ll_base))
                p_g = float(stats.chi2.sf(g_int, df_int))
                log10_p_g = float(stats.chi2.logsf(g_int, df_int) / np.log(10))

                p_main_full = np.zeros(n_cells_total, dtype=np.float64)
                p_sat_full = np.zeros(n_cells_total, dtype=np.float64)
                p_main_full[occ_ids] = p_main_o
                p_sat_full[occ_ids] = y_o / n_o
                auc_base = exact_roc_auc(y, p_main_full[cell_id])
                auc_int = exact_roc_auc(y, p_sat_full[cell_id])
                # Max cell deviation for cells with n >= 500
                big = n_o >= 500
                max_abs_dev = float(np.max(np.abs((y_o[big] / n_o[big]) - p_main_o[big]))) if np.any(big) else 0.0
                redundancy = (
                    "높음(V≥0.30)" if v_val >= 0.30
                    else ("중간(0.15≤V<0.30)" if v_val >= 0.15 else "낮음(V<0.15)")
                )

            int_rows.append({
                "candidate_id": f"CC_{cc_idx:03d}",
                "interaction_type": "cat_x_cat",
                "feature_1": c1,
                "feature_2": c2,
                "measurement_method": "Weighted Binomial Logistic LLR (C(c1)+C(c2) vs Saturated cell model), FULL N=699,689",
                "n_samples": n_rows,
                "llr_g_stat": float(g_int),
                "df": int(df_int),
                "p_value": p_g,
                "log10_p_value": log10_p_g,
                "fdr_q_within_type": np.nan,
                "fdr_q_global": np.nan,
                "base_auc": float(auc_base),
                "int_auc": float(auc_int),
                "delta_auc": float(auc_int - auc_base),
                "base_logloss": float(-ll_base / n_rows),
                "int_logloss": float(-ll_int / n_rows),
                "delta_logloss": float(-(ll_int - ll_base) / n_rows),
                "quad_ctrl_g_stat": np.nan,
                "quad_ctrl_p_value": np.nan,
                "quad_ctrl_log10_p": np.nan,
                "quad_ctrl_fdr_q": np.nan,
                "quad_ctrl_delta_auc": np.nan,
                "quad_ctrl_beta_int": np.nan,
                "quad_ctrl_beta_se": np.nan,
                "pair_association_metric": "cramers_v",
                "pair_association_value": v_val,
                "effect_beta_or_did": max_abs_dev,
                "effect_se": np.nan,
                "effect_metric_name": "max_abs_cell_rate_dev(n≥500)",
                "redundancy_risk": redundancy,
                "n_sparse_cells": n_sparse,
            })
    print(f"    cat×cat done in {time.time()-t4c:.1f}s", flush=True)

    int_df = pd.DataFrame(int_rows)
    # Apply BH-FDR within each type and globally (351 tests)
    for tname in ["num_x_num", "num_x_cat", "cat_x_cat"]:
        m = int_df["interaction_type"] == tname
        int_df.loc[m, "fdr_q_within_type"] = benjamini_hochberg(int_df.loc[m, "p_value"].to_numpy())
    int_df["fdr_q_global"] = benjamini_hochberg(int_df["p_value"].to_numpy())
    int_df["log10_fdr_q_global"] = benjamini_hochberg_log10(int_df["log10_p_value"].to_numpy())
    m_nn = int_df["interaction_type"] == "num_x_num"
    int_df.loc[m_nn, "quad_ctrl_fdr_q"] = benjamini_hochberg(int_df.loc[m_nn, "quad_ctrl_p_value"].to_numpy())

    # Add required descriptive columns
    univ_map = univ_df.set_index("feature")["roc_auc_strength"].to_dict()
    strength_list = []
    int_poss_list = []
    target_sum_list = []
    limits_list = []
    val_list = []
    pattern_notes = []

    top_nn_for_grid = (
        int_df[m_nn]
        .sort_values(["quad_ctrl_g_stat", "delta_auc"], ascending=[False, False])
        .head(15)["candidate_id"]
        .tolist()
    )
    top_nn_raw = int_df[m_nn].sort_values("llr_g_stat", ascending=False).head(5)["candidate_id"].tolist()
    grid_target_ids = set(top_nn_for_grid) | set(top_nn_raw)

    for idx, row in int_df.iterrows():
        c1, c2 = row["feature_1"], row["feature_2"]
        a1, a2 = univ_map.get(c1, np.nan), univ_map.get(c2, np.nan)
        strength = label_strength_llr_delta_auc(row["delta_auc"], row["llr_g_stat"], row["fdr_q_global"])
        strength_list.append(strength)
        target_sum_list.append(f"단변량 AUC강도: {c1}={a1:.4f}, {c2}={a2:.4f}; 결합 base AUC={row['base_auc']:.4f} → int AUC={row['int_auc']:.4f} (Δ={row['delta_auc']:+.5f})")

        if row["interaction_type"] == "num_x_num":
            qg = row["quad_ctrl_g_stat"]
            qq = row["quad_ctrl_fdr_q"]
            qd = row["quad_ctrl_delta_auc"]
            if row["fdr_q_global"] >= 0.05:
                poss = "낮음(비유의)"
                val_need = "아니오"
                lim = "선형 LLR 기준 통계적 비유의; 2차 외 고차/국소 비선형 가능성만 잔존"
            elif qq >= 0.05 or (row["llr_g_stat"] >= 50 and qg < 0.1 * row["llr_g_stat"] and qd < 0.0001):
                poss = "낮음(이차 비선형 혼동 의심)"
                val_need = "낮음(단변량 비선형 변환 우선 점검)"
                lim = f"이차항 통제 후 G={row['llr_g_stat']:.1f}→{qg:.1f} (q={qq:.3g}, ΔAUC={qd:+.5f})로 급감; 상관계수 r={row['pair_association_value']:.3f}로 인한 비선형 대리효과 가능"
            elif qg >= 500 or qd >= 0.001:
                poss = "높음(이차항 통제 후에도 강하게 유지)"
                val_need = "예(5-fold CV OOF 검증 필수)"
                lim = f"대용량 N으로 p값 과대 유의 주의; in-sample LLR/AUC 결과이므로 GBDT/선형 모델 CV 검증 필요. 이차항 통제 후 G={qg:.1f}, ΔAUC={qd:+.5f}"
            elif qg >= 50 or qd >= 0.0002:
                poss = "중간(이차항 통제 후 유의 유지, 효과 소폭)"
                val_need = "예(우선순위 중위 CV 검증)"
                lim = f"효과 크기가 작을 수 있음(이차항 통제 후 G={qg:.1f}, ΔAUC={qd:+.5f}); 고차 비선형 혼동 잔존 가능"
            else:
                poss = "낮음(효과 극소)"
                val_need = "아니오(참고용)"
                lim = f"N=699,689로 극소 효과도 유의 판정(이차항 통제 후 G={qg:.1f}, ΔAUC={qd:+.6f})"

            if row["candidate_id"] in grid_target_ids:
                gd = compute_3x3_grid(c1, c2)
                did = gd["did"]
                # Record 3x3 grid rows
                for a_i, la in enumerate(gd["l1"]):
                    for b_i, lb in enumerate(gd["l2"]):
                        grid_rows.append({
                            "candidate_id": row["candidate_id"],
                            "feature_1": c1,
                            "feature_2": c2,
                            "level_1": la,
                            "level_2": lb,
                            "count": int(gd["counts"][a_i, b_i]),
                            "attrition_rate": float(gd["rates"][a_i, b_i]),
                        })
                p_type = "시너지/증폭형" if abs(did) >= 0.02 and (did * row["effect_beta_or_did"] > 0 or True) else "약한 곡률/임계형"
                # More descriptive check of sign of high-high vs additive
                r_ll, r_lh, r_hl, r_hh = gd["rates"][0, 0], gd["rates"][0, -1], gd["rates"][-1, 0], gd["rates"][-1, -1]
                p_note = f"3×3 DiD={did:+.4f} (LL={r_ll:.2%}, LH={r_lh:.2%}, HL={r_hl:.2%}, HH={r_hh:.2%}, β_int={row['effect_beta_or_did']:+.4f})"
            else:
                p_note = f"β_int={row['effect_beta_or_did']:+.4f} (SE={row['effect_se']:.4f})"

        elif row["interaction_type"] == "num_x_cat":
            if row["fdr_q_global"] >= 0.05:
                poss = "낮음(비유의)"
                val_need = "아니오"
                lim = "범주별 기울기 차이 통계적 비유의"
            elif row["delta_auc"] >= 0.001 or row["llr_g_stat"] >= 500:
                poss = "높음(범주별 기울기 차이 뚜렷)"
                val_need = "예(5-fold CV OOF 검증 필수)"
                lim = f"범주 수 df={row['df']}, 소표본 범주(n<5000)={row['n_sparse_cells']}개; 수치형 단변량 비선형성이 범주별 평균 차이와 결합돼 기울기 차이로 보일 수 있음"
            elif row["delta_auc"] >= 0.0002 or row["llr_g_stat"] >= 50:
                poss = "중간(범주별 기울기 차이 존재, 효과 소폭)"
                val_need = "예(우선순위 중위 CV 검증)"
                lim = f"소표본 범주(n<5000)={row['n_sparse_cells']}개; 효과 크기 작음(ΔAUC={row['delta_auc']:+.5f})"
            else:
                poss = "낮음(효과 극소)"
                val_need = "아니오(참고용)"
                lim = f"대용량 N으로 극소 효과도 유의 판정(ΔAUC={row['delta_auc']:+.6f})"
            p_note = f"범주 간 기울기 범위={row['effect_beta_or_did']:.4f} (log-odds)"

        else:  # cat_x_cat
            if row["df"] == 0:
                poss = "해당 없음(완전 중첩 구조, df=0)"
                val_need = "아니오(중복 계층)"
                lim = "한 범주형 변수가 다른 변수를 완전 결정(구조적 0 셀 존재)"
            elif row["fdr_q_global"] >= 0.05:
                poss = "낮음(비유의)"
                val_need = "아니오"
                lim = f"소표본 셀(n<50)={row['n_sparse_cells']}개; 가법 모형 대비 유의한 잔차 없음"
            elif row["delta_auc"] >= 0.001 or row["llr_g_stat"] >= 500:
                poss = "높음(비선형 셀 효과 뚜렷)"
                val_need = "예(5-fold CV OOF 검증 필수)"
                lim = f"df={row['df']}로 자유도 큼, 소표본 셀(n<50)={row['n_sparse_cells']}개 과적합 주의"
            elif row["delta_auc"] >= 0.0002 or row["llr_g_stat"] >= 50:
                poss = "중간(효과 소폭)"
                val_need = "예(우선순위 중위 CV 검증)"
                lim = f"df={row['df']}, 소표본 셀(n<50)={row['n_sparse_cells']}개"
            else:
                poss = "낮음(효과 극소)"
                val_need = "아니오(참고용)"
                lim = f"대용량 N 유의성 인플레이션 주의(ΔAUC={row['delta_auc']:+.6f})"
            p_note = f"n≥500 셀 최대 가법모형 편차={row['effect_beta_or_did']:.4f}"

        int_poss_list.append(poss)
        limits_list.append(lim)
        val_list.append(val_need)
        pattern_notes.append(p_note)

    int_df["target_relationship_summary"] = target_sum_list
    int_df["relationship_strength"] = strength_list
    int_df["interaction_possibility"] = int_poss_list
    int_df["statistical_limitations"] = limits_list
    int_df["needs_further_validation"] = val_list
    int_df["pattern_note"] = pattern_notes

    int_df = int_df.sort_values(["delta_auc", "llr_g_stat"], ascending=[False, False]).reset_index(drop=True)
    int_df.to_csv(OUT_DIR / "interaction_candidates.csv", index=False, encoding="utf-8-sig")
    if grid_rows:
        pd.DataFrame(grid_rows).to_csv(OUT_DIR / "interaction_2d_grids.csv", index=False, encoding="utf-8-sig")
    print(f"[4] Done in {time.time()-t4:.1f}s. Total {len(int_df)} pairs. Top 5 by ΔAUC: "
          + ", ".join(f"{r.candidate_id}:{r.feature_1}×{r.feature_2}(ΔAUC={r.delta_auc:.5f})" for r in int_df.head(5).itertuples()), flush=True)

    # -----------------------------------------------------------------------
    # 5. Redundancy & Multicollinearity Analysis (Full 699,689 rows)
    # -----------------------------------------------------------------------
    t5 = time.time()
    print("[5] Running Redundancy & Multicollinearity analysis ...", flush=True)

    R_inv = np.linalg.inv(pearson_mat)
    vifs = np.diag(R_inv)
    r2_vals = 1.0 - 1.0 / vifs
    eigvals = np.linalg.eigvalsh(pearson_mat)
    cond_number = float(np.max(eigvals) / np.min(eigvals))

    red_rows = []
    # Feature-level VIF, R^2, top linear predictors, and residual-target relation
    for i, c in enumerate(num_cols):
        others_idx = [k for k in range(len(num_cols)) if k != i]
        # Exact OLS coefficients in standardized space: beta_j = -R_inv[i, j] / R_inv[i, i]
        betas_std = -R_inv[i, others_idx] / R_inv[i, i]
        abs_order = np.argsort(np.abs(betas_std))[::-1]
        top3 = [
            f"{num_cols[others_idx[k]]}({betas_std[k]:+.3f})"
            for k in abs_order[:3]
        ]

        # Residual of standardized x_i regressed on other 19 numeric features
        z_hat = Z_num[:, others_idx] @ betas_std
        resid = Z_num[:, i] - z_hat
        resid_std = float(resid.std(ddof=0))
        r_orig = float(stats.pearsonr(Z_num[:, i], y)[0])
        r_resid = float(stats.pearsonr(resid, y)[0])
        auc_orig = max(exact_roc_auc(y, Z_num[:, i]), 1.0 - exact_roc_auc(y, Z_num[:, i]))
        auc_resid = max(exact_roc_auc(y, resid), 1.0 - exact_roc_auc(y, resid))

        # Original-scale residual std
        orig_resid_std = float(resid_std * num_stds[i])

        flag = (
            "심각(VIF≥10)" if vifs[i] >= 10
            else ("주의(VIF≥5)" if vifs[i] >= 5 else ("다소 높음(VIF≥2.5)" if vifs[i] >= 2.5 else "양호(VIF<2.5)"))
        )
        red_rows.append({
            "record_type": "feature_vif_r2",
            "feature_1": c,
            "feature_2": "OTHER_19_NUMERIC",
            "pearson_r": np.nan,
            "spearman_rho": np.nan,
            "vif": float(vifs[i]),
            "ols_r2": float(r2_vals[i]),
            "top_predictors_std_beta": "; ".join(top3),
            "residual_std_standardized": resid_std,
            "residual_std_original": orig_resid_std,
            "target_r_feature1": r_orig,
            "target_r_feature2": np.nan,
            "target_r_residual": r_resid,
            "target_auc_strength_f1": float(auc_orig),
            "target_auc_strength_residual": float(auc_resid),
            "diff_target_auc_strength": np.nan,
            "ratio_target_auc_strength": np.nan,
            "redundancy_flag": flag,
            "notes": f"잔차 AUC강도={auc_resid:.4f} (원래={auc_orig:.4f}, Δ={auc_resid-auc_orig:+.4f})",
        })

    # High-correlation numeric pairs (|r| >= 0.30 or |rho| >= 0.30)
    high_corr_pairs = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            rv = float(pearson_mat[i, j])
            rhov = float(spearman_mat[i, j])
            if abs(rv) >= 0.30 or abs(rhov) >= 0.30:
                high_corr_pairs.append((i, j, rv, rhov))
    high_corr_pairs.sort(key=lambda x: max(abs(x[2]), abs(x[3])), reverse=True)

    for i, j, rv, rhov in high_corr_pairs:
        c1, c2 = num_cols[i], num_cols[j]
        x1, x2 = x_dict[c1], x_dict[c2]
        z1, z2 = z_dict[c1], z_dict[c2]

        # Pairwise linear residual: z1 - r * z2
        resid_pair = z1 - rv * z2
        resid_std_std = float(resid_pair.std(ddof=0))
        resid_std_orig = float(resid_std_std * num_stds[i])
        r_resid_y = float(stats.pearsonr(resid_pair, y)[0])
        auc_resid_y = max(exact_roc_auc(y, resid_pair), 1.0 - exact_roc_auc(y, resid_pair))

        # Simple difference & ratio candidate (raw scale, safe denominator)
        diff_raw = x1 - x2
        auc_diff = max(exact_roc_auc(y, diff_raw), 1.0 - exact_roc_auc(y, diff_raw))
        r_diff = float(stats.pearsonr(diff_raw, y)[0])
        # Ratio x1 / (|x2| + eps_scale) — use +1.0 if min(x2) >= 0 else clip
        if x2.min() >= 0:
            ratio_raw = x1 / (x2 + 1.0)
            ratio_note = f"{c1}/({c2}+1)"
        else:
            ratio_raw = x1 / (np.abs(x2) + 1.0)
            ratio_note = f"{c1}/(|{c2}|+1)"
        auc_ratio = max(exact_roc_auc(y, ratio_raw), 1.0 - exact_roc_auc(y, ratio_raw))
        r_ratio = float(stats.pearsonr(ratio_raw, y)[0])

        r_f1 = float(stats.pearsonr(z1, y)[0])
        r_f2 = float(stats.pearsonr(z2, y)[0])
        a1 = max(exact_roc_auc(y, x1), 1.0 - exact_roc_auc(y, x1))
        a2 = max(exact_roc_auc(y, x2), 1.0 - exact_roc_auc(y, x2))
        best_orig_auc = max(a1, a2)

        flag = (
            "매우 강한 상관(|r|≥0.70)" if abs(rv) >= 0.70
            else ("강한 상관(|r|≥0.50)" if abs(rv) >= 0.50 else "중간 상관(|r|≥0.30 또는 |ρ|≥0.30)")
        )
        red_rows.append({
            "record_type": "high_corr_pair",
            "feature_1": c1,
            "feature_2": c2,
            "pearson_r": rv,
            "spearman_rho": rhov,
            "vif": float(1.0 / max(1.0 - rv * rv, 1e-12)),
            "ols_r2": float(rv * rv),
            "top_predictors_std_beta": f"{c1} = {rv:+.3f}*{c2} (표준화)",
            "residual_std_standardized": resid_std_std,
            "residual_std_original": resid_std_orig,
            "target_r_feature1": r_f1,
            "target_r_feature2": r_f2,
            "target_r_residual": r_resid_y,
            "target_auc_strength_f1": float(a1),
            "target_auc_strength_residual": float(auc_resid_y),
            "diff_target_auc_strength": float(auc_diff),
            "ratio_target_auc_strength": float(auc_ratio),
            "redundancy_flag": flag,
            "notes": (
                f"원래maxAUC={best_orig_auc:.4f}; 잔차AUC={auc_resid_y:.4f}(r={r_resid_y:+.4f}); "
                f"차이({c1}-{c2}) AUC={auc_diff:.4f}(r={r_diff:+.4f}); "
                f"비율({ratio_note}) AUC={auc_ratio:.4f}(r={r_ratio:+.4f})"
            ),
        })

    # Also test notable algebraic candidate pairs even if slightly lower correlation (cat-pair nesting note)
    red_df = pd.DataFrame(red_rows)
    red_df.to_csv(OUT_DIR / "redundancy_analysis.csv", index=False, encoding="utf-8-sig")
    print(f"[5] Done in {time.time()-t5:.1f}s. Condition number={cond_number:.2f}, "
          f"High corr pairs={len(high_corr_pairs)}, max VIF={vifs.max():.2f} ({num_cols[int(np.argmax(vifs))]})", flush=True)

    # -----------------------------------------------------------------------
    # 6. Visualizations (5 Korean-font charts)
    # -----------------------------------------------------------------------
    t6 = time.time()
    print("[6] Generating 5 Korean-font visualizations ...", flush=True)

    # Plot 1: Numeric Pearson (lower) / Spearman (upper) Split Heatmap
    fig, ax = plt.subplots(figsize=(15.5, 13.5))
    n_num = len(num_cols)
    split_mat = np.zeros((n_num, n_num), dtype=np.float64)
    for i in range(n_num):
        for j in range(n_num):
            if i > j:
                split_mat[i, j] = pearson_mat[i, j]
            elif i < j:
                split_mat[i, j] = spearman_mat[i, j]
            else:
                split_mat[i, j] = np.nan

    cmap = sns.diverging_palette(230, 15, as_cmap=True)
    im = ax.imshow(split_mat, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(n_num))
    ax.set_yticks(range(n_num))
    ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(num_cols, fontsize=8.5)
    for i in range(n_num):
        for j in range(n_num):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", color="#666666", fontsize=8)
            else:
                val = split_mat[i, j]
                if abs(val) >= 0.05:
                    color = "white" if abs(val) >= 0.55 else "#1a1a1a"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=6.5, fontweight="bold" if abs(val) >= 0.30 else "normal")
    cbar = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("상관계수 (Pearson r / Spearman ρ)", fontsize=10)
    # Divider line along diagonal
    ax.plot([-0.5, n_num - 0.5], [-0.5, n_num - 0.5], color="#333333", linewidth=1.2)
    ax.set_title("수치형 20개 변수 상관 히트맵\n하삼각: Pearson r (선형)  |  상삼각: Spearman ρ (단조)  [Train 전체 N=699,689]", fontsize=13.5, fontweight="bold", pad=14)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "01_numeric_correlation_heatmap.png", dpi=160)
    plt.close(fig)

    # Plot 2: Numeric x Categorical Correlation Ratio (eta) Heatmap
    fig, ax = plt.subplots(figsize=(11.5, 11.0))
    # Sort rows by max eta descending
    row_order = np.argsort(eta_mat.max(axis=1))[::-1]
    eta_sorted = eta_mat[row_order]
    y_labels = [num_cols[k] for k in row_order]
    sns.heatmap(
        eta_sorted,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=max(0.85, float(eta_sorted.max())),
        xticklabels=CAT_COLS,
        yticklabels=y_labels,
        linewidths=0.4,
        linecolor="#e0e0e0",
        cbar_kws={"label": "상관비 (Correlation Ratio, η)"},
        ax=ax,
        annot_kws={"size": 8.0},
    )
    ax.set_xticklabels(CAT_COLS, rotation=25, ha="right", fontsize=9.5)
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.set_title("수치형(20) × 범주형·불리언(7) 상관비(η) 히트맵\n범주에 의해 설명되는 수치형 분산 비율의 제곱근  [Train 전체 N=699,689]", fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "02_num_cat_eta_heatmap.png", dpi=160)
    plt.close(fig)

    # Plot 3: Top 6 Nonlinear Numeric Features — Binned Attrition Curves vs Linear Logistic
    top_nl = nl_df.head(6).reset_index(drop=True)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))
    axes = axes.flatten()
    for idx, row in top_nl.iterrows():
        ax = axes[idx]
        c = row["feature"]
        cd = nl_cache[c]
        xm = cd["x_means"]
        rates = cd["rates"] * 100.0
        lo = cd["ci_lo"] * 100.0
        hi = cd["ci_hi"] * 100.0
        lp = cd["lin_probs"] * 100.0

        ax.errorbar(xm, rates, yerr=[rates - lo, hi - rates], fmt="-o", color="#1f77b4",
                    linewidth=2.2, markersize=6, capsize=3, label="구간별 실제 퇴사율 (95% CI)")
        ax.plot(xm, lp, "--", color="#d62728", linewidth=1.8, label="단순 선형 로지스틱 예측")
        ax.axhline(base_rate * 100.0, color="#888888", linestyle=":", linewidth=1.2, label=f"전체 평균 ({base_rate*100:.1f}%)")
        ax.set_title(
            f"{c}\n[{row['pattern_class']}]\n"
            f"r={row['pearson_r']:+.3f}, ρ={row['spearman_rho']:+.3f}, ΔAUC(bin-lin)={row['delta_auc_bin']:+.4f}, G_bin={row['g_bin_vs_lin']:.0f}",
            fontsize=9.5, fontweight="bold", pad=6
        )
        ax.set_xlabel(f"{c} (구간 평균)", fontsize=9)
        ax.set_ylabel("퇴사율 (%)", fontsize=9)
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7.8, loc="best")
    fig.suptitle("비선형성 상위 6개 수치형 변수의 구간별 퇴사율 곡선 (ΔAUC_bin 기준)  [Train 전체 N=699,689]", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_DIR / "03_top_nonlinear_curves.png", dpi=160)
    plt.close(fig)

    # Plot 4: Top 6 Interaction Heatmaps (mix: top 4 num×num surviving quad control, top 1 num×cat, top 1 cat×cat)
    nn_surv = int_df[int_df["interaction_type"] == "num_x_num"].sort_values(
        ["quad_ctrl_delta_auc", "quad_ctrl_g_stat"], ascending=[False, False]
    ).head(4)
    nc_top = int_df[int_df["interaction_type"] == "num_x_cat"].sort_values(
        ["delta_auc", "llr_g_stat"], ascending=[False, False]
    ).head(1)
    cc_top = int_df[int_df["interaction_type"] == "cat_x_cat"].sort_values(
        ["delta_auc", "llr_g_stat"], ascending=[False, False]
    ).head(1)
    plot_pairs = pd.concat([nn_surv, nc_top, cc_top], ignore_index=True)

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.6))
    axes = axes.flatten()
    for idx, row in plot_pairs.iterrows():
        ax = axes[idx]
        c1, c2 = row["feature_1"], row["feature_2"]
        itype = row["interaction_type"]
        if itype == "num_x_num":
            gd = compute_3x3_grid(c1, c2)
            mat = gd["rates"] * 100.0
            cnts = gd["counts"]
            annot = np.array([[f"{mat[r, k]:.1f}%\n(n={cnts[r, k]:,})" if not np.isnan(mat[r, k]) else "N/A"
                               for k in range(mat.shape[1])] for r in range(mat.shape[0])])
            sns.heatmap(mat, annot=annot, fmt="", cmap="RdYlBu_r", center=base_rate * 100.0,
                        xticklabels=gd["l2"], yticklabels=gd["l1"], ax=ax, annot_kws={"size": 8.0},
                        cbar_kws={"label": "퇴사율 (%)"})
            ax.set_xlabel(c2, fontsize=9.5)
            ax.set_ylabel(c1, fontsize=9.5)
            ax.set_title(
                f"[num×num] {c1} × {c2}\n"
                f"G={row['llr_g_stat']:.0f} → 이차통제 G={row['quad_ctrl_g_stat']:.0f} | ΔAUC_q={row['quad_ctrl_delta_auc']:+.4f} | DiD={gd['did']:+.3f}",
                fontsize=9.3, fontweight="bold"
            )
        elif itype == "num_x_cat":
            x1 = x_dict[c1]
            q1, q2 = np.quantile(x1, [1/3, 2/3])
            if q1 == q2:
                u = np.sort(np.unique(x1))
                g1 = np.searchsorted(u, x1)
                l1 = [str(v) for v in u]
            else:
                g1 = np.where(x1 <= q1, 0, np.where(x1 <= q2, 1, 2))
                l1 = [f"하(≤{q1:g})", f"중({q1:g}~{q2:g})", f"상(>{q2:g})"]
            # Limit displayed categories to top 8 by sample size if > 8
            cat_vc = df[c2].value_counts()
            cats_show = cat_vc.index[:8].tolist()
            sub_mask = df[c2].isin(cats_show).to_numpy()
            mat = np.full((len(l1), len(cats_show)), np.nan)
            cnts = np.zeros((len(l1), len(cats_show)), dtype=int)
            for r in range(len(l1)):
                for k, cv in enumerate(cats_show):
                    m = (g1 == r) & (df[c2].to_numpy() == cv)
                    cnts[r, k] = int(m.sum())
                    if cnts[r, k] > 0:
                        mat[r, k] = float(y[m].mean()) * 100.0
            annot = np.array([[f"{mat[r, k]:.1f}%" if not np.isnan(mat[r, k]) else ""
                               for k in range(mat.shape[1])] for r in range(mat.shape[0])])
            sns.heatmap(mat, annot=annot, fmt="", cmap="RdYlBu_r", center=base_rate * 100.0,
                        xticklabels=cats_show, yticklabels=l1, ax=ax, annot_kws={"size": 7.8},
                        cbar_kws={"label": "퇴사율 (%)"})
            ax.set_xticklabels(cats_show, rotation=28, ha="right", fontsize=8)
            ax.set_xlabel(c2, fontsize=9.5)
            ax.set_ylabel(c1, fontsize=9.5)
            ax.set_title(
                f"[num×cat] {c1} × {c2}\n"
                f"G={row['llr_g_stat']:.0f} (df={row['df']}) | ΔAUC={row['delta_auc']:+.4f}",
                fontsize=9.3, fontweight="bold"
            )
        else:  # cat_x_cat
            cats1 = df[c1].value_counts().index[:8].tolist()
            cats2 = df[c2].value_counts().index[:8].tolist()
            mat = np.full((len(cats1), len(cats2)), np.nan)
            cnts = np.zeros((len(cats1), len(cats2)), dtype=int)
            for r, v1 in enumerate(cats1):
                for k, v2 in enumerate(cats2):
                    m = (df[c1].to_numpy() == v1) & (df[c2].to_numpy() == v2)
                    cnts[r, k] = int(m.sum())
                    if cnts[r, k] > 0:
                        mat[r, k] = float(y[m].mean()) * 100.0
            annot = np.array([[f"{mat[r, k]:.1f}%" if not np.isnan(mat[r, k]) else ""
                               for k in range(mat.shape[1])] for r in range(mat.shape[0])])
            sns.heatmap(mat, annot=annot, fmt="", cmap="RdYlBu_r", center=base_rate * 100.0,
                        xticklabels=cats2, yticklabels=cats1, ax=ax, annot_kws={"size": 7.5},
                        cbar_kws={"label": "퇴사율 (%)"})
            ax.set_xticklabels(cats2, rotation=28, ha="right", fontsize=8)
            ax.set_yticklabels(cats1, rotation=0, fontsize=8)
            ax.set_xlabel(c2, fontsize=9.5)
            ax.set_ylabel(c1, fontsize=9.5)
            ax.set_title(
                f"[cat×cat] {c1} × {c2}\n"
                f"G={row['llr_g_stat']:.0f} (df={row['df']}) | ΔAUC={row['delta_auc']:+.4f}",
                fontsize=9.3, fontweight="bold"
            )
    fig.suptitle("상호작용 검정 상위 후보의 2D 조건부 퇴사율 히트맵 (전체 평균 17.8% 기준)  [Train 전체 N=699,689]", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_DIR / "04_top_interaction_heatmaps.png", dpi=160)
    plt.close(fig)

    # Plot 5: Multicollinearity VIF & R² horizontal bar chart
    vif_df = red_df[red_df["record_type"] == "feature_vif_r2"].sort_values("vif", ascending=True).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 9.0), sharey=True)
    y_pos = np.arange(len(vif_df))
    colors_vif = ["#d62728" if v >= 10 else ("#ff7f0e" if v >= 5 else ("#f0c040" if v >= 2.5 else "#2a7ab0")) for v in vif_df["vif"]]
    ax1.barh(y_pos, vif_df["vif"], color=colors_vif, edgecolor="white")
    ax1.axvline(5.0, color="#ff7f0e", linestyle="--", linewidth=1.3, label="주의 기준 (VIF=5)")
    ax1.axvline(10.0, color="#d62728", linestyle="--", linewidth=1.3, label="심각 기준 (VIF=10)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(vif_df["feature_1"], fontsize=9.5)
    for i, v in enumerate(vif_df["vif"]):
        ax1.text(v + max(vif_df["vif"].max() * 0.015, 0.1), i, f"{v:.2f}", va="center", fontsize=8.2)
    ax1.set_xlabel("VIF (분산 팽창 계수)", fontsize=10.5)
    ax1.set_title("변수별 VIF (Variance Inflation Factor)", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", alpha=0.25)

    colors_r2 = ["#d62728" if r >= 0.9 else ("#ff7f0e" if r >= 0.8 else ("#f0c040" if r >= 0.5 else "#2a7ab0")) for r in vif_df["ols_r2"]]
    ax2.barh(y_pos, vif_df["ols_r2"], color=colors_r2, edgecolor="white")
    ax2.axvline(0.5, color="#f0c040", linestyle="--", linewidth=1.3, label="R²=0.50")
    ax2.axvline(0.8, color="#ff7f0e", linestyle="--", linewidth=1.3, label="R²=0.80")
    for i, r in enumerate(vif_df["ols_r2"]):
        ax2.text(r + 0.012, i, f"{r:.3f}", va="center", fontsize=8.2)
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("다중회귀 R² (= 1 − 1/VIF)", fontsize=10.5)
    ax2.set_title("나머지 19개 수치형 변수로 설명되는 비율 (R²)", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(f"수치형 20개 변수 다중공선성 진단 (상관행렬 조건수 κ = {cond_number:.1f})  [Train 전체 N=699,689]", fontsize=14, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(PLOT_DIR / "05_multicollinearity_vif_r2.png", dpi=160)
    plt.close(fig)
    print(f"[6] Done in {time.time()-t6:.1f}s. All 5 plots saved.", flush=True)

    # -----------------------------------------------------------------------
    # 7. Save Run Summary JSON
    # -----------------------------------------------------------------------
    elapsed = time.time() - t_start
    summary = {
        "mission": "Mission B — Statistical Feature Candidate Discovery",
        "train_path": str(TRAIN_PATH),
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_numeric": len(num_cols),
        "n_categorical_incl_bool": len(CAT_COLS),
        "target_distribution": {"No": n_neg, "Yes": n_pos, "attrition_rate": base_rate},
        "random_seed": SEED,
        "mi_numeric_sample_size": MI_SAMPLE_SIZE,
        "mi_numeric_neighbors": MI_N_NEIGHBORS,
        "multiple_testing_correction": "Benjamini-Hochberg FDR (q-value, plus log10-space BH to avoid underflow)",
        "id_leakage_check": id_check,
        "multicollinearity": {
            "correlation_matrix_condition_number": cond_number,
            "max_vif": float(vifs.max()),
            "max_vif_feature": num_cols[int(np.argmax(vifs))],
            "n_vif_ge_5": int((vifs >= 5).sum()),
            "n_vif_ge_10": int((vifs >= 10).sum()),
            "n_high_corr_pairs_ge_030": len(high_corr_pairs),
        },
        "counts": {
            "univariate_features": len(univ_df),
            "feature_relationships_rows": len(feat_rel_df),
            "nonlinear_features": len(nl_df),
            "interaction_total_pairs": len(int_df),
            "interaction_num_x_num": int((int_df["interaction_type"] == "num_x_num").sum()),
            "interaction_num_x_cat": int((int_df["interaction_type"] == "num_x_cat").sum()),
            "interaction_cat_x_cat": int((int_df["interaction_type"] == "cat_x_cat").sum()),
            "interaction_fdr_sig_global": int((int_df["fdr_q_global"] < 0.05).sum()),
            "interaction_nn_quad_ctrl_sig": int((int_df.loc[int_df["interaction_type"] == "num_x_num", "quad_ctrl_fdr_q"] < 0.05).sum()),
            "interaction_needs_validation": int(int_df["needs_further_validation"].str.startswith("예").sum()),
        },
        "top_univariate_numeric": univ_df[univ_df["dtype_group"] == "numeric"][
            ["feature", "cohens_d", "roc_auc_strength", "pearson_r", "spearman_rho", "mi_sampled_nats"]
        ].head(10).to_dict(orient="records"),
        "top_univariate_categorical": univ_df[univ_df["dtype_group"] != "numeric"][
            ["feature", "cramers_v", "rate_gap", "cv5_auc", "mi_full_exact_nats"]
        ].to_dict(orient="records"),
        "top_nonlinear": nl_df[
            ["feature", "pattern_class", "pearson_r", "spearman_rho", "delta_auc_quad", "delta_auc_bin", "g_bin_vs_lin"]
        ].head(10).to_dict(orient="records"),
        "top_interactions_overall": int_df[
            ["candidate_id", "interaction_type", "feature_1", "feature_2", "llr_g_stat", "df", "delta_auc", "quad_ctrl_g_stat", "quad_ctrl_delta_auc", "interaction_possibility"]
        ].head(15).to_dict(orient="records"),
        "elapsed_seconds": round(elapsed, 2),
        "outputs": [
            "run_mission_b.py",
            "univariate_target_stats.csv",
            "categorical_target_breakdown.csv",
            "feature_relationships.csv",
            "numeric_pearson_matrix.csv",
            "numeric_spearman_matrix.csv",
            "cat_cat_cramers_v_matrix.csv",
            "num_cat_eta_matrix.csv",
            "nonlinear_analysis.csv",
            "nonlinear_bins.csv",
            "interaction_candidates.csv",
            "interaction_2d_grids.csv",
            "redundancy_analysis.csv",
            "run_summary.json",
            "plots/01_numeric_correlation_heatmap.png",
            "plots/02_num_cat_eta_heatmap.png",
            "plots/03_top_nonlinear_curves.png",
            "plots/04_top_interaction_heatmaps.png",
            "plots/05_multicollinearity_vif_r2.png",
        ],
    }
    with open(OUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Mission B] COMPLETE in {elapsed:.1f}s! Summary saved to {OUT_DIR / 'run_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
