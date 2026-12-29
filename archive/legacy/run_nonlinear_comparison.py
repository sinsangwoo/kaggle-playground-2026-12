"""비선형 모델 3종(LightGBM, CatBoost, Random Forest) 비교 및 일반화 안정성 분석.

기존 파일 및 실험 산출물은 수정·덮어쓰기하지 않으며,
모든 결과는 experiments/nonlinear_comparison_<timestamp>/ 아래에 독립적으로 저장한다.

통제 조건:
- 동일 데이터(train.csv 699,689행, test.csv 299,867행)
- 동일 타깃 매핑({"No": 0, "Yes": 1})
- 동일 기존 Feature 27개 (수치형 20개 + 문자열 범주형 6개 + bool 범주형 1개; 신규 Feature 없음)
- 동일 Stratified 80:20 분할 (random_state=42)
- Validation 조기 종료/하이퍼파라미터 튜닝 없음 (누수 방지)
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import catboost
import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from catboost import CatBoostClassifier, Pool
from scipy.stats import ks_2samp, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from baseline_config import PROJECT_DIR, get_default_config
from observability import (
    configure_korean_font,
    encode_and_validate_target,
    save_json,
    split_feature_types,
    validate_data_path,
    validate_predictions,
    validate_schema,
)


# ---------------------------------------------------------------------------
# 공통 유틸리티
# ---------------------------------------------------------------------------
def _record_warnings(
    caught: List[warnings.WarningMessage],
    stage: str,
    target_list: List[Dict[str, Any]],
) -> None:
    for w in caught:
        entry = {
            "stage": stage,
            "category": w.category.__name__,
            "message": str(w.message),
            "filename": Path(w.filename).name if w.filename else "",
            "lineno": int(w.lineno) if w.lineno else 0,
        }
        target_list.append(entry)
        print(f"  [경고 | {stage}] {entry['category']}: {entry['message']}")


def _compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_prob_clip = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "official_metric_name": "ROC-AUC",
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob_clip)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "pred_prob_stats": {
            "mean": float(np.mean(y_prob)),
            "std": float(np.std(y_prob)),
            "min": float(np.min(y_prob)),
            "q01": float(np.quantile(y_prob, 0.01)),
            "q05": float(np.quantile(y_prob, 0.05)),
            "q25": float(np.quantile(y_prob, 0.25)),
            "median": float(np.median(y_prob)),
            "q75": float(np.quantile(y_prob, 0.75)),
            "q95": float(np.quantile(y_prob, 0.95)),
            "q99": float(np.quantile(y_prob, 0.99)),
            "max": float(np.max(y_prob)),
        },
        "pred_prob_by_class": {
            "no_mean": float(np.mean(y_prob[y_true == 0])),
            "no_std": float(np.std(y_prob[y_true == 0])),
            "no_median": float(np.median(y_prob[y_true == 0])),
            "yes_mean": float(np.mean(y_prob[y_true == 1])),
            "yes_std": float(np.std(y_prob[y_true == 1])),
            "yes_median": float(np.median(y_prob[y_true == 1])),
            "mean_separation": float(np.mean(y_prob[y_true == 1]) - np.mean(y_prob[y_true == 0])),
        },
    }


def _compute_numeric_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # 이산형에 가까운 변수는 고유값 기반 빈 사용
        vals = np.unique(np.concatenate([ref, cur]))
        eps = 1e-6
        ref_counts = np.array([(ref == v).sum() for v in vals], dtype=np.float64)
        cur_counts = np.array([(cur == v).sum() for v in vals], dtype=np.float64)
    else:
        edges = edges.copy()
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)
        eps = 1e-6
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1.0), eps, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1.0), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _compute_cat_psi_tvd(
    ref_series: pd.Series,
    cur_series: pd.Series,
) -> Tuple[float, float]:
    ref_vc = ref_series.astype(str).value_counts(normalize=True)
    cur_vc = cur_series.astype(str).value_counts(normalize=True)
    all_cats = sorted(set(ref_vc.index) | set(cur_vc.index))
    eps = 1e-6
    p = np.array([float(ref_vc.get(c, 0.0)) for c in all_cats], dtype=np.float64)
    q = np.array([float(cur_vc.get(c, 0.0)) for c in all_cats], dtype=np.float64)
    tvd = 0.5 * float(np.sum(np.abs(q - p)))
    p_c = np.clip(p, eps, None)
    q_c = np.clip(q, eps, None)
    psi = float(np.sum((q_c - p_c) * np.log(q_c / p_c)))
    return psi, tvd


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 3) if path.exists() else 0.0


# ---------------------------------------------------------------------------
# 1. Train-Test 분포 차이 분석
# ---------------------------------------------------------------------------
def analyze_train_test_distribution(
    df_train_full: pd.DataFrame,
    df_test: pd.DataFrame,
    X_train_split: pd.DataFrame,
    X_val_split: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    out_dir: Path,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n[분석 1] Train-Test 분포 차이 및 학습 범위 외삽 점검")

    # 1-1. 수치형 변수 분포 비교
    num_rows: List[Dict[str, Any]] = []
    for col in numeric_cols:
        tr = df_train_full[col].to_numpy(dtype=np.float64)
        te = df_test[col].to_numpy(dtype=np.float64)
        trs = X_train_split[col].to_numpy(dtype=np.float64)
        vas = X_val_split[col].to_numpy(dtype=np.float64)

        tr_mean, tr_std = float(np.mean(tr)), float(np.std(tr))
        te_mean, te_std = float(np.mean(te)), float(np.std(te))
        pooled_std = math.sqrt(0.5 * (tr_std**2 + te_std**2)) + 1e-12
        smd_tt = (te_mean - tr_mean) / pooled_std
        ks_tt = ks_2samp(tr, te)
        psi_tt = _compute_numeric_psi(tr, te, n_bins=10)

        # Split reference floor (X_train vs X_val)
        trs_std = float(np.std(trs))
        vas_std = float(np.std(vas))
        smd_tv = (float(np.mean(vas)) - float(np.mean(trs))) / (math.sqrt(0.5 * (trs_std**2 + vas_std**2)) + 1e-12)
        ks_tv = ks_2samp(trs, vas)
        psi_tv = _compute_numeric_psi(trs, vas, n_bins=10)

        tr_min, tr_max = float(np.min(tr)), float(np.max(tr))
        te_min, te_max = float(np.min(te)), float(np.max(te))
        below_full = int((te < tr_min).sum())
        above_full = int((te > tr_max).sum())

        trs_min, trs_max = float(np.min(trs)), float(np.max(trs))
        below_split_test = int((te < trs_min).sum())
        above_split_test = int((te > trs_max).sum())
        below_split_val = int((vas < trs_min).sum())
        above_split_val = int((vas > trs_max).sum())

        tr_q = np.quantile(tr, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
        te_q = np.quantile(te, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])

        num_rows.append(
            {
                "column": col,
                "train_mean": tr_mean,
                "test_mean": te_mean,
                "mean_diff": te_mean - tr_mean,
                "train_std": tr_std,
                "test_std": te_std,
                "smd_train_test": smd_tt,
                "abs_smd_train_test": abs(smd_tt),
                "ks_stat_train_test": float(ks_tt.statistic),
                "ks_pval_train_test": float(ks_tt.pvalue),
                "psi_train_test": psi_tt,
                "abs_smd_train_val_ref": abs(smd_tv),
                "ks_stat_train_val_ref": float(ks_tv.statistic),
                "psi_train_val_ref": psi_tv,
                "train_min": tr_min,
                "train_max": tr_max,
                "test_min": te_min,
                "test_max": te_max,
                "train_q01": float(tr_q[0]),
                "test_q01": float(te_q[0]),
                "train_q05": float(tr_q[1]),
                "test_q05": float(te_q[1]),
                "train_q25": float(tr_q[2]),
                "test_q25": float(te_q[2]),
                "train_median": float(tr_q[3]),
                "test_median": float(te_q[3]),
                "train_q75": float(tr_q[4]),
                "test_q75": float(te_q[4]),
                "train_q95": float(tr_q[5]),
                "test_q95": float(te_q[5]),
                "train_q99": float(tr_q[6]),
                "test_q99": float(te_q[6]),
                "test_below_full_train_min_cnt": below_full,
                "test_below_full_train_min_pct": 100.0 * below_full / len(te),
                "test_above_full_train_max_cnt": above_full,
                "test_above_full_train_max_pct": 100.0 * above_full / len(te),
                "test_oob_full_train_total_cnt": below_full + above_full,
                "test_oob_full_train_total_pct": 100.0 * (below_full + above_full) / len(te),
                "xtrain_split_min": trs_min,
                "xtrain_split_max": trs_max,
                "test_oob_split_train_cnt": below_split_test + above_split_test,
                "test_oob_split_train_pct": 100.0 * (below_split_test + above_split_test) / len(te),
                "val_oob_split_train_cnt": below_split_val + above_split_val,
                "val_oob_split_train_pct": 100.0 * (below_split_val + above_split_val) / len(vas),
                "test_lt_train_q01_pct": 100.0 * float((te < tr_q[0]).mean()),
                "test_gt_train_q99_pct": 100.0 * float((te > tr_q[6]).mean()),
            }
        )

    num_shift_df = pd.DataFrame(num_rows).sort_values("psi_train_test", ascending=False).reset_index(drop=True)
    num_shift_df.to_csv(out_dir / "numeric_distribution_shift.csv", index=False, encoding="utf-8-sig")

    # 1-2. 범주형 변수 분포 비교
    cat_detail_rows: List[Dict[str, Any]] = []
    cat_summary_rows: List[Dict[str, Any]] = []
    for col in categorical_cols:
        tr_s = df_train_full[col].astype(str)
        te_s = df_test[col].astype(str)
        trs_s = X_train_split[col].astype(str)
        vas_s = X_val_split[col].astype(str)

        tr_vc = tr_s.value_counts()
        te_vc = te_s.value_counts()
        tr_cats = set(tr_vc.index)
        te_cats = set(te_vc.index)
        trs_cats = set(trs_s.unique())
        vas_cats = set(vas_s.unique())

        unseen_in_test = sorted(te_cats - tr_cats)
        missing_in_test = sorted(tr_cats - te_cats)
        unseen_in_test_vs_split = sorted(te_cats - trs_cats)
        unseen_in_val_vs_split = sorted(vas_cats - trs_cats)

        unseen_test_rows = int(te_s.isin(unseen_in_test).sum())
        unseen_test_split_rows = int(te_s.isin(unseen_in_test_vs_split).sum())
        unseen_val_split_rows = int(vas_s.isin(unseen_in_val_vs_split).sum())

        psi_tt, tvd_tt = _compute_cat_psi_tvd(tr_s, te_s)
        psi_tv, tvd_tv = _compute_cat_psi_tvd(trs_s, vas_s)

        max_abs_diff = 0.0
        for cat in sorted(tr_cats | te_cats):
            tc = int(tr_vc.get(cat, 0))
            tec = int(te_vc.get(cat, 0))
            tp = tc / len(tr_s)
            tep = tec / len(te_s)
            diff_pp = (tep - tp) * 100.0
            max_abs_diff = max(max_abs_diff, abs(diff_pp))
            cat_detail_rows.append(
                {
                    "column": col,
                    "category": cat,
                    "train_count": tc,
                    "train_pct": tp * 100.0,
                    "test_count": tec,
                    "test_pct": tep * 100.0,
                    "diff_pct_pt": diff_pp,
                    "abs_diff_pct_pt": abs(diff_pp),
                    "in_train": cat in tr_cats,
                    "in_test": cat in te_cats,
                }
            )

        cat_summary_rows.append(
            {
                "column": col,
                "n_categories_train": len(tr_cats),
                "n_categories_test": len(te_cats),
                "tvd_train_test": tvd_tt,
                "psi_train_test": psi_tt,
                "max_abs_diff_pct_pt": max_abs_diff,
                "tvd_train_val_ref": tvd_tv,
                "psi_train_val_ref": psi_tv,
                "unseen_in_test_count": len(unseen_in_test),
                "unseen_in_test_values": unseen_in_test,
                "unseen_in_test_rows": unseen_test_rows,
                "missing_in_test_count": len(missing_in_test),
                "missing_in_test_values": missing_in_test,
                "unseen_in_test_vs_split_rows": unseen_test_split_rows,
                "unseen_in_val_vs_split_rows": unseen_val_split_rows,
            }
        )

    cat_detail_df = pd.DataFrame(cat_detail_rows)
    cat_summary_df = pd.DataFrame(cat_summary_rows).sort_values("psi_train_test", ascending=False).reset_index(drop=True)
    cat_detail_df.to_csv(out_dir / "categorical_distribution_shift.csv", index=False, encoding="utf-8-sig")
    cat_summary_df.to_csv(out_dir / "categorical_summary.csv", index=False, encoding="utf-8-sig")

    # 1-3. 범주 조합 분포 차이
    combo_defs = [
        ("department", "job_role"),
        ("department", "work_mode"),
        ("job_role", "work_mode"),
    ]
    combo_rows: List[Dict[str, Any]] = []
    for c1, c2 in combo_defs:
        tr_c = df_train_full[c1].astype(str) + " | " + df_train_full[c2].astype(str)
        te_c = df_test[c1].astype(str) + " | " + df_test[c2].astype(str)
        trs_c = X_train_split[c1].astype(str) + " | " + X_train_split[c2].astype(str)
        vas_c = X_val_split[c1].astype(str) + " | " + X_val_split[c2].astype(str)

        psi_tt, tvd_tt = _compute_cat_psi_tvd(tr_c, te_c)
        psi_tv, tvd_tv = _compute_cat_psi_tvd(trs_c, vas_c)
        unseen_te = set(te_c.unique()) - set(tr_c.unique())
        unseen_va = set(vas_c.unique()) - set(trs_c.unique())
        combo_rows.append(
            {
                "combo": f"{c1} × {c2}",
                "n_combos_train": int(tr_c.nunique()),
                "n_combos_test": int(te_c.nunique()),
                "unseen_in_test_count": len(unseen_te),
                "unseen_in_test_rows": int(te_c.isin(unseen_te).sum()),
                "unseen_in_val_vs_split_count": len(unseen_va),
                "unseen_in_val_vs_split_rows": int(vas_c.isin(unseen_va).sum()),
                "tvd_train_test": tvd_tt,
                "psi_train_test": psi_tt,
                "tvd_train_val_ref": tvd_tv,
                "psi_train_val_ref": psi_tv,
            }
        )
    combo_df = pd.DataFrame(combo_rows)
    combo_df.to_csv(out_dir / "categorical_combo_shift.csv", index=False, encoding="utf-8-sig")

    # 1-4. 수치형 변수 간 상관관계 변화 (Pearson r)
    corr_tr = df_train_full[list(numeric_cols)].corr()
    corr_te = df_test[list(numeric_cols)].corr()
    corr_trs = X_train_split[list(numeric_cols)].corr()
    corr_vas = X_val_split[list(numeric_cols)].corr()

    pair_rows: List[Dict[str, Any]] = []
    cols_l = list(numeric_cols)
    for i in range(len(cols_l)):
        for j in range(i + 1, len(cols_l)):
            a, b = cols_l[i], cols_l[j]
            r_tr = float(corr_tr.loc[a, b])
            r_te = float(corr_te.loc[a, b])
            r_trs = float(corr_trs.loc[a, b])
            r_vas = float(corr_vas.loc[a, b])
            pair_rows.append(
                {
                    "feature_a": a,
                    "feature_b": b,
                    "corr_train": r_tr,
                    "corr_test": r_te,
                    "diff_test_minus_train": r_te - r_tr,
                    "abs_diff_train_test": abs(r_te - r_tr),
                    "abs_diff_train_val_ref": abs(r_vas - r_trs),
                }
            )
    corr_df = pd.DataFrame(pair_rows).sort_values("abs_diff_train_test", ascending=False).reset_index(drop=True)
    corr_df.to_csv(out_dir / "correlation_shift_pairs.csv", index=False, encoding="utf-8-sig")

    oob_any = num_shift_df[num_shift_df["test_oob_full_train_total_cnt"] > 0]
    unseen_any = cat_summary_df[cat_summary_df["unseen_in_test_count"] > 0]

    print(f"  • 수치형 최대 PSI (Train vs Test): {num_shift_df['psi_train_test'].max():.6f} "
          f"({num_shift_df.iloc[0]['column']}) | 기준선(Train vs Val) 최대: {num_shift_df['psi_train_val_ref'].max():.6f}")
    print(f"  • 수치형 최대 |SMD| (Train vs Test): {num_shift_df['abs_smd_train_test'].max():.6f} | "
          f"최대 KS: {num_shift_df['ks_stat_train_test'].max():.6f}")
    print(f"  • 학습 범위(전체 Train min~max) 이탈 Test 행이 존재하는 수치형 변수 수: {len(oob_any)}개")
    if len(oob_any) > 0:
        for _, r in oob_any.iterrows():
            print(f"    - {r['column']}: train=[{r['train_min']}, {r['train_max']}], "
                  f"test=[{r['test_min']}, {r['test_max']}], "
                  f"oob={int(r['test_oob_full_train_total_cnt']):,}건 ({r['test_oob_full_train_total_pct']:.4f}%)")
    print(f"  • 범주형 최대 TVD (Train vs Test): {cat_summary_df['tvd_train_test'].max():.6f} "
          f"({cat_summary_df.iloc[0]['column']}) | 미관측 Test 범주 존재 변수 수: {len(unseen_any)}개")
    print(f"  • 상관계수 최대 |Δr| (Train vs Test): {corr_df['abs_diff_train_test'].max():.6f} "
          f"({corr_df.iloc[0]['feature_a']} ~ {corr_df.iloc[0]['feature_b']}) | "
          f"기준선(Train vs Val) 최대 |Δr|: {corr_df['abs_diff_train_val_ref'].max():.6f}")

    summary = {
        "numeric_max_psi": float(num_shift_df["psi_train_test"].max()),
        "numeric_max_psi_col": str(num_shift_df.iloc[0]["column"]),
        "numeric_max_psi_val_ref": float(num_shift_df["psi_train_val_ref"].max()),
        "numeric_max_abs_smd": float(num_shift_df["abs_smd_train_test"].max()),
        "numeric_max_ks": float(num_shift_df["ks_stat_train_test"].max()),
        "numeric_max_ks_val_ref": float(num_shift_df["ks_stat_train_val_ref"].max()),
        "numeric_oob_full_train_features_count": int(len(oob_any)),
        "numeric_oob_full_train_features": oob_any[
            [
                "column",
                "train_min",
                "train_max",
                "test_min",
                "test_max",
                "test_below_full_train_min_cnt",
                "test_above_full_train_max_cnt",
                "test_oob_full_train_total_pct",
            ]
        ].to_dict(orient="records"),
        "numeric_oob_split_train_features": num_shift_df[num_shift_df["test_oob_split_train_cnt"] > 0][
            [
                "column",
                "xtrain_split_min",
                "xtrain_split_max",
                "test_min",
                "test_max",
                "test_oob_split_train_cnt",
                "test_oob_split_train_pct",
                "val_oob_split_train_cnt",
            ]
        ].to_dict(orient="records"),
        "categorical_max_tvd": float(cat_summary_df["tvd_train_test"].max()),
        "categorical_max_tvd_col": str(cat_summary_df.iloc[0]["column"]),
        "categorical_max_psi": float(cat_summary_df["psi_train_test"].max()),
        "categorical_unseen_in_test_count": int(len(unseen_any)),
        "categorical_summary": cat_summary_df.to_dict(orient="records"),
        "combo_shift": combo_df.to_dict(orient="records"),
        "corr_max_abs_diff": float(corr_df["abs_diff_train_test"].max()),
        "corr_mean_abs_diff": float(corr_df["abs_diff_train_test"].mean()),
        "corr_max_abs_diff_val_ref": float(corr_df["abs_diff_train_val_ref"].max()),
        "corr_mean_abs_diff_val_ref": float(corr_df["abs_diff_train_val_ref"].mean()),
        "corr_frobenius_diff_train_test": float(np.linalg.norm((corr_te - corr_tr).to_numpy())),
        "corr_frobenius_diff_train_val_ref": float(np.linalg.norm((corr_vas - corr_trs).to_numpy())),
        "top_10_corr_shifts": corr_df.head(10).to_dict(orient="records"),
    }
    save_json(summary, out_dir / "distribution_shift_summary.json")
    return summary


# ---------------------------------------------------------------------------
# 2. 구조적 외삽 경계 탐색 (Synthetic Boundary Probe)
# ---------------------------------------------------------------------------
def run_boundary_extrapolation_probe(
    X_train_split: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    probe_features: Sequence[str],
    predict_fns: Dict[str, Any],
    out_dir: Path,
) -> pd.DataFrame:
    """실제 Test 분포와 별도로, Train 범위 안/밖에서 각 모델 예측의 구조적 반응을 점검한다."""
    # 기준행: 수치형 중앙값, 범주형 최빈값
    base_row: Dict[str, Any] = {}
    for c in numeric_cols:
        base_row[c] = float(X_train_split[c].median())
    for c in categorical_cols:
        mode_val = X_train_split[c].mode().iloc[0]
        base_row[c] = mode_val

    rows: List[Dict[str, Any]] = []
    for feat in probe_features:
        vals = X_train_split[feat].to_numpy(dtype=np.float64)
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = vmax - vmin
        q01, q05, q25, q50, q75, q95, q99 = [float(x) for x in np.quantile(vals, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])]
        grid = [
            ("train_min - 30%span", vmin - 0.30 * span),
            ("train_min - 15%span", vmin - 0.15 * span),
            ("train_min", vmin),
            ("train_q01", q01),
            ("train_q05", q05),
            ("train_q25", q25),
            ("train_median", q50),
            ("train_q75", q75),
            ("train_q95", q95),
            ("train_q99", q99),
            ("train_max", vmax),
            ("train_max + 15%span", vmax + 0.15 * span),
            ("train_max + 30%span", vmax + 0.30 * span),
        ]
        probe_df = pd.DataFrame([base_row.copy() for _ in grid])
        probe_df[feat] = [g[1] for g in grid]

        preds_map = {mname: fn(probe_df) for mname, fn in predict_fns.items()}
        for i, (g_label, g_val) in enumerate(grid):
            row: Dict[str, Any] = {
                "feature": feat,
                "grid_label": g_label,
                "grid_value": g_val,
                "is_outside_train_range": g_val < vmin or g_val > vmax,
            }
            for mname, p_arr in preds_map.items():
                row[f"prob_{mname}"] = float(p_arr[i])
            rows.append(row)

    probe_res = pd.DataFrame(rows)
    probe_res.to_csv(out_dir / "extrapolation_boundary_probe.csv", index=False, encoding="utf-8-sig")
    return probe_res


# ---------------------------------------------------------------------------
# 3. 구간별 / 범주별 성능 분석 & 모델 간 불일치 분석 & Paired Bootstrap
# ---------------------------------------------------------------------------
def analyze_subgroups_and_agreements(
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    val_preds: Dict[str, np.ndarray],
    test_preds: Dict[str, np.ndarray],
    X_train_split: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    key_numeric_cols: Sequence[str],
    out_dir: Path,
    dist_dir: Path,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n[분석 2] 구간별·범주별 성능, 모델 간 불일치 및 Paired Bootstrap")

    model_names = list(val_preds.keys())

    # 3-1. 수치형 5분위 + 양 끝단(꼬리) 구간별 Validation 성능
    num_bin_rows: List[Dict[str, Any]] = []
    for col in key_numeric_cols:
        tr_vals = X_train_split[col].to_numpy(dtype=np.float64)
        va_vals = X_val[col].to_numpy(dtype=np.float64)

        # 5분위 (Train 기준)
        q_edges = np.unique(np.quantile(tr_vals, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
        if len(q_edges) >= 3:
            for bi in range(len(q_edges) - 1):
                lo, hi = float(q_edges[bi]), float(q_edges[bi + 1])
                if bi == 0:
                    mask = va_vals <= hi
                    lbl = f"Q{bi+1} (<= {hi:.2f})"
                elif bi == len(q_edges) - 2:
                    mask = va_vals > lo
                    lbl = f"Q{bi+1} (> {lo:.2f})"
                else:
                    mask = (va_vals > lo) & (va_vals <= hi)
                    lbl = f"Q{bi+1} ({lo:.2f}~{hi:.2f})"
                n = int(mask.sum())
                n_pos = int(y_val[mask].sum())
                row: Dict[str, Any] = {
                    "feature": col,
                    "bin_scheme": "quintile",
                    "bin_label": lbl,
                    "n_samples": n,
                    "n_pos": n_pos,
                    "pos_rate": float(n_pos / n) if n else None,
                    "low_sample_flag": (n < 500) or (n_pos < 50) or (n - n_pos < 50),
                }
                for m in model_names:
                    row[f"auc_{m}"] = _safe_auc(y_val[mask], val_preds[m][mask])
                num_bin_rows.append(row)

        # 꼬리 구간 (Train P01 / P05 / P95 / P99 기준)
        p01, p05, p95, p99 = [float(x) for x in np.quantile(tr_vals, [0.01, 0.05, 0.95, 0.99])]
        tail_defs = [
            ("< P01", va_vals < p01),
            ("P01~P05", (va_vals >= p01) & (va_vals < p05)),
            ("P05~P95", (va_vals >= p05) & (va_vals <= p95)),
            ("P95~P99", (va_vals > p95) & (va_vals <= p99)),
            ("> P99", va_vals > p99),
        ]
        for lbl, mask in tail_defs:
            n = int(mask.sum())
            if n == 0:
                continue
            n_pos = int(y_val[mask].sum())
            row = {
                "feature": col,
                "bin_scheme": "tail_percentile",
                "bin_label": lbl,
                "n_samples": n,
                "n_pos": n_pos,
                "pos_rate": float(n_pos / n) if n else None,
                "low_sample_flag": (n < 500) or (n_pos < 50) or (n - n_pos < 50),
            }
            for m in model_names:
                row[f"auc_{m}"] = _safe_auc(y_val[mask], val_preds[m][mask])
            num_bin_rows.append(row)

    num_bin_df = pd.DataFrame(num_bin_rows)
    num_bin_df.to_csv(out_dir / "numeric_bin_performance.csv", index=False, encoding="utf-8-sig")

    # 3-2. 범주형 변수별 Validation 성능
    cat_perf_rows: List[Dict[str, Any]] = []
    for col in categorical_cols:
        va_s = X_val[col].astype(str).to_numpy()
        tr_vc = X_train_split[col].astype(str).value_counts()
        for cat in sorted(np.unique(va_s)):
            mask = va_s == cat
            n = int(mask.sum())
            n_pos = int(y_val[mask].sum())
            row = {
                "feature": col,
                "category": cat,
                "train_split_count": int(tr_vc.get(cat, 0)),
                "val_count": n,
                "val_pos": n_pos,
                "val_pos_rate": float(n_pos / n) if n else None,
                "low_sample_flag": (n < 500) or (n_pos < 50) or (n - n_pos < 50),
            }
            for m in model_names:
                row[f"auc_{m}"] = _safe_auc(y_val[mask], val_preds[m][mask])
            if "catboost" in val_preds and "lightgbm" in val_preds:
                a_cb, a_lgb = row["auc_catboost"], row["auc_lightgbm"]
                row["cb_minus_lgb"] = (a_cb - a_lgb) if (a_cb is not None and a_lgb is not None) else None
            if "catboost" in val_preds and "baseline_logreg" in val_preds:
                a_cb, a_lr = row["auc_catboost"], row["auc_baseline_logreg"]
                row["cb_minus_logreg"] = (a_cb - a_lr) if (a_cb is not None and a_lr is not None) else None
            cat_perf_rows.append(row)

    cat_perf_df = pd.DataFrame(cat_perf_rows)
    cat_perf_df.to_csv(out_dir / "categorical_group_performance.csv", index=False, encoding="utf-8-sig")

    # 3-3. 범주 조합별 Validation 성능 (CatBoost 특성 분석용)
    combo_perf_rows: List[Dict[str, Any]] = []
    for c1, c2 in [("department", "work_mode"), ("department", "job_role"), ("job_role", "work_mode")]:
        va_combo = (X_val[c1].astype(str) + " | " + X_val[c2].astype(str)).to_numpy()
        tr_combo_vc = (X_train_split[c1].astype(str) + " | " + X_train_split[c2].astype(str)).value_counts()
        for val_k in sorted(np.unique(va_combo)):
            mask = va_combo == val_k
            n = int(mask.sum())
            n_pos = int(y_val[mask].sum())
            row = {
                "combo_type": f"{c1} × {c2}",
                "combo_value": val_k,
                "train_split_count": int(tr_combo_vc.get(val_k, 0)),
                "val_count": n,
                "val_pos": n_pos,
                "val_pos_rate": float(n_pos / n) if n else None,
                "low_sample_flag": (n < 500) or (n_pos < 50) or (n - n_pos < 50),
            }
            for m in model_names:
                row[f"auc_{m}"] = _safe_auc(y_val[mask], val_preds[m][mask])
            if "catboost" in val_preds and "lightgbm" in val_preds:
                a_cb, a_lgb = row["auc_catboost"], row["auc_lightgbm"]
                row["cb_minus_lgb"] = (a_cb - a_lgb) if (a_cb is not None and a_lgb is not None) else None
            if "catboost" in val_preds and "random_forest" in val_preds:
                a_cb, a_rf = row["auc_catboost"], row["auc_random_forest"]
                row["cb_minus_rf"] = (a_cb - a_rf) if (a_cb is not None and a_rf is not None) else None
            combo_perf_rows.append(row)

    combo_perf_df = pd.DataFrame(combo_perf_rows)
    combo_perf_df.to_csv(out_dir / "categorical_combo_performance.csv", index=False, encoding="utf-8-sig")

    # 3-4. 모델 간 예측 차이 및 Val vs Test 예측 확률 분포 비교
    val_test_dist_rows: List[Dict[str, Any]] = []
    for m in model_names:
        pv = val_preds[m]
        val_test_dist_rows.append(
            {
                "model": m,
                "split": "validation",
                "n": int(len(pv)),
                "mean": float(np.mean(pv)),
                "std": float(np.std(pv)),
                "min": float(np.min(pv)),
                "q01": float(np.quantile(pv, 0.01)),
                "q05": float(np.quantile(pv, 0.05)),
                "q25": float(np.quantile(pv, 0.25)),
                "median": float(np.median(pv)),
                "q75": float(np.quantile(pv, 0.75)),
                "q95": float(np.quantile(pv, 0.95)),
                "q99": float(np.quantile(pv, 0.99)),
                "max": float(np.max(pv)),
                "pred_ge_05_pct": 100.0 * float((pv >= 0.5).mean()),
            }
        )
        if m in test_preds:
            pt = test_preds[m]
            val_test_dist_rows.append(
                {
                    "model": m,
                    "split": "test",
                    "n": int(len(pt)),
                    "mean": float(np.mean(pt)),
                    "std": float(np.std(pt)),
                    "min": float(np.min(pt)),
                    "q01": float(np.quantile(pt, 0.01)),
                    "q05": float(np.quantile(pt, 0.05)),
                    "q25": float(np.quantile(pt, 0.25)),
                    "median": float(np.median(pt)),
                    "q75": float(np.quantile(pt, 0.75)),
                    "q95": float(np.quantile(pt, 0.95)),
                    "q99": float(np.quantile(pt, 0.99)),
                    "max": float(np.max(pt)),
                    "pred_ge_05_pct": 100.0 * float((pt >= 0.5).mean()),
                }
            )
    pd.DataFrame(val_test_dist_rows).to_csv(dist_dir / "val_vs_test_prediction_dist.csv", index=False, encoding="utf-8-sig")

    # 모델 쌍별 예측 일치도 / 차이
    agreement_rows: List[Dict[str, Any]] = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            m1, m2 = model_names[i], model_names[j]
            diff_v = np.abs(val_preds[m1] - val_preds[m2])
            r_v = float(np.corrcoef(val_preds[m1], val_preds[m2])[0, 1])
            rho_v = float(spearmanr(val_preds[m1], val_preds[m2]).statistic)
            entry = {
                "model_a": m1,
                "model_b": m2,
                "val_pearson": r_v,
                "val_spearman": rho_v,
                "val_mean_abs_diff": float(np.mean(diff_v)),
                "val_q95_abs_diff": float(np.quantile(diff_v, 0.95)),
                "val_max_abs_diff": float(np.max(diff_v)),
                "val_binary_disagree_at_05_pct": 100.0 * float(((val_preds[m1] >= 0.5) != (val_preds[m2] >= 0.5)).mean()),
            }
            if m1 in test_preds and m2 in test_preds:
                diff_t = np.abs(test_preds[m1] - test_preds[m2])
                entry["test_pearson"] = float(np.corrcoef(test_preds[m1], test_preds[m2])[0, 1])
                entry["test_spearman"] = float(spearmanr(test_preds[m1], test_preds[m2]).statistic)
                entry["test_mean_abs_diff"] = float(np.mean(diff_t))
                entry["test_q95_abs_diff"] = float(np.quantile(diff_t, 0.95))
            agreement_rows.append(entry)
    save_json({"pairwise_agreement": agreement_rows}, dist_dir / "inter_model_agreement.json")

    # 불일치(LightGBM vs CatBoost vs RF)가 큰 그룹 확인
    disagree_rows: List[Dict[str, Any]] = []
    pairs_to_check = [("lightgbm", "catboost"), ("lightgbm", "random_forest"), ("catboost", "random_forest")]
    for m1, m2 in pairs_to_check:
        if m1 not in val_preds or m2 not in val_preds:
            continue
        abs_d = np.abs(val_preds[m1] - val_preds[m2])
        for col in ["department", "job_role", "work_mode", "education_level"]:
            va_s = X_val[col].astype(str).to_numpy()
            for cat in sorted(np.unique(va_s)):
                mask = va_s == cat
                disagree_rows.append(
                    {
                        "pair": f"{m1} vs {m2}",
                        "feature": col,
                        "group": cat,
                        "n_samples": int(mask.sum()),
                        "mean_abs_diff": float(np.mean(abs_d[mask])),
                        "q95_abs_diff": float(np.quantile(abs_d[mask], 0.95)),
                    }
                )
    pd.DataFrame(disagree_rows).sort_values(["pair", "mean_abs_diff"], ascending=[True, False]).to_csv(
        out_dir / "disagreement_by_group.csv", index=False, encoding="utf-8-sig"
    )

    # 3-5. Paired Stratified Bootstrap ROC-AUC 차이 검정 (B=200)
    print("  • Paired Stratified Bootstrap ROC-AUC 차이 계산 (B=200)...")
    rng = np.random.default_rng(42)
    pos_idx = np.where(y_val == 1)[0]
    neg_idx = np.where(y_val == 0)[0]
    n_boot = 200
    boot_aucs: Dict[str, np.ndarray] = {m: np.empty(n_boot, dtype=np.float64) for m in model_names}
    for b in range(n_boot):
        s_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        s_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([s_pos, s_neg])
        yb = y_val[idx]
        for m in model_names:
            boot_aucs[m][b] = roc_auc_score(yb, val_preds[m][idx])

    boot_summary: Dict[str, Any] = {
        "n_bootstrap": n_boot,
        "random_seed": 42,
        "model_auc_ci95": {},
        "pairwise_delta_auc": [],
    }
    for m in model_names:
        lo, hi = np.quantile(boot_aucs[m], [0.025, 0.975])
        boot_summary["model_auc_ci95"][m] = {
            "point": float(roc_auc_score(y_val, val_preds[m])),
            "boot_mean": float(np.mean(boot_aucs[m])),
            "boot_std": float(np.std(boot_aucs[m])),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
        }
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            m1, m2 = model_names[i], model_names[j]
            deltas = boot_aucs[m1] - boot_aucs[m2]
            lo, hi = np.quantile(deltas, [0.025, 0.975])
            boot_summary["pairwise_delta_auc"].append(
                {
                    "model_a": m1,
                    "model_b": m2,
                    "point_diff_a_minus_b": float(
                        roc_auc_score(y_val, val_preds[m1]) - roc_auc_score(y_val, val_preds[m2])
                    ),
                    "boot_mean_diff": float(np.mean(deltas)),
                    "boot_std_diff": float(np.std(deltas)),
                    "ci95_low": float(lo),
                    "ci95_high": float(hi),
                    "prob_a_gt_b": float(np.mean(deltas > 0)),
                    "ci95_excludes_zero": bool((lo > 0) or (hi < 0)),
                }
            )
    save_json(boot_summary, out_dir / "paired_bootstrap_auc_diff.json")

    return {
        "numeric_bin_df": num_bin_df,
        "cat_perf_df": cat_perf_df,
        "combo_perf_df": combo_perf_df,
        "val_test_dist_rows": val_test_dist_rows,
        "agreement_rows": agreement_rows,
        "bootstrap": boot_summary,
    }


# ---------------------------------------------------------------------------
# 4. 한국어 시각화 10종 생성
# ---------------------------------------------------------------------------
def generate_all_plots(
    out_dir: Path,
    preferred_fonts: Sequence[str],
    comparison_rows: List[Dict[str, Any]],
    hist_lgb: pd.DataFrame,
    hist_cb: pd.DataFrame,
    hist_rf: pd.DataFrame,
    y_val: np.ndarray,
    val_preds: Dict[str, np.ndarray],
    test_preds: Dict[str, np.ndarray],
    imp_maps: Dict[str, pd.DataFrame],
    num_shift_df: pd.DataFrame,
    cat_summary_df: pd.DataFrame,
    probe_df: pd.DataFrame,
    num_bin_df: pd.DataFrame,
    cat_perf_df: pd.DataFrame,
    histgb_ref_auc: float,
) -> Dict[str, str]:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    selected_font = configure_korean_font(preferred_fonts)
    paths: Dict[str, str] = {}

    palette = {
        "baseline_logreg": "#457b9d",
        "histgb_ref": "#8d99ae",
        "lightgbm": "#e76f51",
        "catboost": "#2a9d8f",
        "random_forest": "#e9c46a",
    }
    labels_kr = {
        "baseline_logreg": "Logistic Regression (기존)",
        "histgb_ref": "HistGB (기존 참고)",
        "lightgbm": "LightGBM",
        "catboost": "CatBoost",
        "random_forest": "Random Forest",
    }

    # 1. 전체 ROC-AUC 비교 (Train vs Val)
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    names = [r["display_name"] for r in comparison_rows]
    x = np.arange(len(names))
    w = 0.36
    val_aucs = [r["val_roc_auc"] for r in comparison_rows]
    tr_aucs = [r["train_roc_auc"] if r["train_roc_auc"] is not None else np.nan for r in comparison_rows]

    bars_tr = ax.bar(x - w / 2, [0 if np.isnan(v) else v for v in tr_aucs], width=w, label="Train ROC-AUC", color="#a8dadc", edgecolor="#333333", linewidth=0.5)
    bars_va = ax.bar(x + w / 2, val_aucs, width=w, label="Validation ROC-AUC", color="#e76f51", edgecolor="#333333", linewidth=0.5)
    for b, v in zip(bars_tr, tr_aucs):
        if np.isnan(v):
            ax.text(b.get_x() + b.get_width() / 2, 0.822, "미기록", ha="center", va="bottom", fontsize=7.8, color="#555555")
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.0007, f"{v:.5f}", ha="center", va="bottom", fontsize=8.0, rotation=12)
    for b, v in zip(bars_va, val_aucs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0007, f"{v:.5f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", rotation=12)

    valid_vals = [v for v in (val_aucs + tr_aucs) if not np.isnan(v)]
    y_lo = max(0.5, min(valid_vals) - 0.01)
    y_hi = min(1.0, max(valid_vals) + 0.014)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(x, names, fontsize=9.8)
    ax.set_ylabel("ROC-AUC", fontsize=11)
    ax.set_title("모델별 Train / Validation ROC-AUC 비교 (동일 Stratified 80:20 분할)", fontsize=12.8, pad=12)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9.8)
    fig.tight_layout()
    p = plots_dir / "01_model_roc_auc_comparison.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["01_model_roc_auc_comparison"] = str(p)

    # 2. 학습 곡선 — ROC-AUC (Train vs Val)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=False)
    for ax, (mname, hdf, xlab) in zip(
        axes,
        [
            ("lightgbm", hist_lgb, "부스팅 반복 횟수 (Iteration)"),
            ("catboost", hist_cb, "부스팅 반복 횟수 (Iteration)"),
            ("random_forest", hist_rf, "앙상블 트리 수 (n_estimators)"),
        ],
    ):
        ax.plot(hdf["step"], hdf["train_auc"], color="#1d3557", lw=2.0, marker="o" if mname == "random_forest" else None, markersize=4, label="Train ROC-AUC")
        ax.plot(hdf["step"], hdf["val_auc"], color=palette[mname], lw=2.2, marker="s" if mname == "random_forest" else None, markersize=4, label="Validation ROC-AUC")
        if mname == "random_forest" and "oob_auc" in hdf.columns and hdf["oob_auc"].notna().any():
            oob_final = float(hdf["oob_auc"].dropna().iloc[-1])
            ax.axhline(oob_final, color="#6c757d", linestyle="--", lw=1.3, label=f"최종 OOB AUC ({oob_final:.5f})")
        best_idx = int(hdf["val_auc"].idxmax())
        best_step = int(hdf.loc[best_idx, "step"])
        best_v = float(hdf.loc[best_idx, "val_auc"])
        ax.axvline(best_step, color="#888888", linestyle=":", lw=1.2)
        ax.annotate(f"Val 최고: {best_v:.5f}\n(step={best_step})", xy=(best_step, best_v), xytext=(0.48, 0.16), textcoords="axes fraction",
                    fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))
        ax.set_title(f"{labels_kr[mname]} 학습 곡선 (ROC-AUC)", fontsize=11.5)
        ax.set_xlabel(xlab, fontsize=10)
        ax.set_ylabel("ROC-AUC", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("모델별 학습 진행에 따른 Train vs Validation ROC-AUC 변화 (조기 종료 미적용, 관측 전용)", fontsize=13, y=1.02)
    fig.tight_layout()
    p = plots_dir / "02_training_curves_auc.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["02_training_curves_auc"] = str(p)

    # 3. 학습 곡선 — LogLoss (Train vs Val)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=False)
    for ax, (mname, hdf, xlab) in zip(
        axes,
        [
            ("lightgbm", hist_lgb, "부스팅 반복 횟수 (Iteration)"),
            ("catboost", hist_cb, "부스팅 반복 횟수 (Iteration)"),
            ("random_forest", hist_rf, "앙상블 트리 수 (n_estimators)"),
        ],
    ):
        ax.plot(hdf["step"], hdf["train_logloss"], color="#1d3557", lw=2.0, marker="o" if mname == "random_forest" else None, markersize=4, label="Train LogLoss")
        ax.plot(hdf["step"], hdf["val_logloss"], color=palette[mname], lw=2.2, marker="s" if mname == "random_forest" else None, markersize=4, label="Validation LogLoss")
        best_idx = int(hdf["val_logloss"].idxmin())
        best_step = int(hdf.loc[best_idx, "step"])
        best_v = float(hdf.loc[best_idx, "val_logloss"])
        ax.axvline(best_step, color="#888888", linestyle=":", lw=1.2)
        ax.annotate(f"Val 최저: {best_v:.5f}\n(step={best_step})", xy=(best_step, best_v), xytext=(0.48, 0.72), textcoords="axes fraction",
                    fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))
        ax.set_title(f"{labels_kr[mname]} 학습 곡선 (LogLoss)", fontsize=11.5)
        ax.set_xlabel(xlab, fontsize=10)
        ax.set_ylabel("LogLoss", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("모델별 학습 진행에 따른 Train vs Validation LogLoss 변화 (조기 종료 미적용, 관측 전용)", fontsize=13, y=1.02)
    fig.tight_layout()
    p = plots_dir / "03_training_curves_logloss.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["03_training_curves_logloss"] = str(p)

    # 4. 실제 클래스별 예측 확률 분포 (2×2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), sharex=True, sharey=True)
    bins = np.linspace(0.0, 1.0, 51)
    for ax, mname in zip(axes.ravel(), ["baseline_logreg", "lightgbm", "catboost", "random_forest"]):
        yp = val_preds[mname]
        p_no, p_yes = yp[y_val == 0], yp[y_val == 1]
        auc_v = roc_auc_score(y_val, yp)
        ax.hist(p_no, bins=bins, density=True, alpha=0.52, color="#2a9d8f", label=f"실제 잔류 No (평균={p_no.mean():.3f})")
        ax.hist(p_yes, bins=bins, density=True, alpha=0.52, color="#e76f51", label=f"실제 퇴사 Yes (평균={p_yes.mean():.3f})")
        ax.axvline(0.5, color="#264653", linestyle="--", lw=1.2, label="임계값 0.50")
        ax.set_title(f"{labels_kr[mname]} (AUC={auc_v:.5f}, 평균 격차={p_yes.mean()-p_no.mean():.3f})", fontsize=11)
        ax.set_xlabel("예측 퇴사 확률 P(Yes)", fontsize=9.8)
        ax.set_ylabel("확률 밀도", fontsize=9.8)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.4)
    fig.suptitle("실제 퇴사자(Yes) vs 잔류자(No) 예측 확률 분포 비교 (Validation)", fontsize=13.2, y=1.01)
    fig.tight_layout()
    p = plots_dir / "04_prob_dist_by_class_all_models.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["04_prob_dist_by_class_all_models"] = str(p)

    # 5. 원본 변수 기준 정규화 Feature Importance 비교 (상위 20개)
    merged_imp = None
    for mname, idf in imp_maps.items():
        sub = idf[["original_feature", "importance_share"]].rename(columns={"importance_share": mname})
        merged_imp = sub if merged_imp is None else merged_imp.merge(sub, on="original_feature", how="outer")
    merged_imp = merged_imp.fillna(0.0)
    merged_imp["avg_share"] = merged_imp[["lightgbm", "catboost", "random_forest"]].mean(axis=1)
    top_imp = merged_imp.sort_values("avg_share", ascending=False).head(20).iloc[::-1]

    fig, ax = plt.subplots(figsize=(11.2, 8.2))
    y_pos = np.arange(len(top_imp))
    bh = 0.26
    ax.barh(y_pos + bh, top_imp["lightgbm"] * 100, height=bh, color=palette["lightgbm"], label="LightGBM (split 비율)")
    ax.barh(y_pos, top_imp["catboost"] * 100, height=bh, color=palette["catboost"], label="CatBoost (PredictionValuesChange)")
    ax.barh(y_pos - bh, top_imp["random_forest"] * 100, height=bh, color=palette["random_forest"], label="Random Forest (Gini/Impurity 합)")
    ax.set_yticks(y_pos, top_imp["original_feature"], fontsize=9.5)
    ax.set_xlabel("모델 내 상대 중요도 비중 (%, 모델별 산출 기준 상이)", fontsize=10.5)
    ax.set_title("원본 변수 기준 상대 중요도 비교 (상위 20개 / 주의: 산출 방식이 모델마다 다름)", fontsize=12.2, pad=12)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9.2)
    fig.tight_layout()
    p = plots_dir / "05_feature_importance_comparison.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["05_feature_importance_comparison"] = str(p)

    # 6. Train-Test 분포 차이 요약 (수치형 PSI·KS & 범주형 TVD vs Train-Val 기준선)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.6))
    ns = num_shift_df.sort_values("psi_train_test", ascending=True)
    y_n = np.arange(len(ns))
    axes[0].barh(y_n + 0.18, ns["psi_train_test"], height=0.35, color="#e76f51", label="Train vs Test")
    axes[0].barh(y_n - 0.18, ns["psi_train_val_ref"], height=0.35, color="#457b9d", alpha=0.8, label="Train vs Val (분할 기준선)")
    axes[0].axvline(0.10, color="#6c757d", linestyle="--", lw=1.0, label="참고 기준 (PSI=0.10)")
    axes[0].set_yticks(y_n, ns["column"], fontsize=8.5)
    axes[0].set_xlabel("PSI (Population Stability Index)", fontsize=9.8)
    axes[0].set_title("수치형 20개 PSI", fontsize=11.5)
    axes[0].legend(loc="lower right", fontsize=8.2)
    axes[0].grid(axis="x", alpha=0.25)

    ns2 = num_shift_df.sort_values("ks_stat_train_test", ascending=True)
    axes[1].barh(y_n + 0.18, ns2["ks_stat_train_test"], height=0.35, color="#e76f51", label="Train vs Test")
    axes[1].barh(y_n - 0.18, ns2["ks_stat_train_val_ref"], height=0.35, color="#457b9d", alpha=0.8, label="Train vs Val (분할 기준선)")
    axes[1].set_yticks(y_n, ns2["column"], fontsize=8.5)
    axes[1].set_xlabel("KS 통계량 (최대 누적분포 차이)", fontsize=9.8)
    axes[1].set_title("수치형 20개 KS 통계량", fontsize=11.5)
    axes[1].legend(loc="lower right", fontsize=8.2)
    axes[1].grid(axis="x", alpha=0.25)

    cs = cat_summary_df.sort_values("tvd_train_test", ascending=True)
    y_c = np.arange(len(cs))
    axes[2].barh(y_c + 0.18, cs["tvd_train_test"] * 100, height=0.35, color="#2a9d8f", label="Train vs Test")
    axes[2].barh(y_c - 0.18, cs["tvd_train_val_ref"] * 100, height=0.35, color="#457b9d", alpha=0.8, label="Train vs Val (분할 기준선)")
    axes[2].set_yticks(y_c, cs["column"], fontsize=9.2)
    axes[2].set_xlabel("TVD (Total Variation Distance, %p)", fontsize=9.8)
    axes[2].set_title("범주형 7개 TVD", fontsize=11.5)
    axes[2].legend(loc="lower right", fontsize=8.2)
    axes[2].grid(axis="x", alpha=0.25)

    fig.suptitle("Train vs Test 분포 차이 vs 내부 분할(Train vs Val) 노이즈 기준선", fontsize=13.2, y=1.01)
    fig.tight_layout()
    p = plots_dir / "06_train_test_shift_summary.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["06_train_test_shift_summary"] = str(p)

    # 7. 구조적 외삽 경계 탐색 (Synthetic Boundary Probe)
    probe_feats = probe_df["feature"].unique().tolist()
    n_pf = len(probe_feats)
    ncols = 2
    nrows = math.ceil(n_pf / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.2, 4.4 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, feat in zip(axes_arr, probe_feats):
        sub = probe_df[probe_df["feature"] == feat].sort_values("grid_value")
        xs = sub["grid_value"].to_numpy()
        tr_row = num_shift_df[num_shift_df["column"] == feat].iloc[0]
        tr_min, tr_max = float(tr_row["xtrain_split_min"]), float(tr_row["xtrain_split_max"])
        te_min, te_max = float(tr_row["test_min"]), float(tr_row["test_max"])
        ax.axvspan(xs.min(), tr_min, color="#ffdddd", alpha=0.45, label="학습 범위 밖")
        ax.axvspan(tr_max, xs.max(), color="#ffdddd", alpha=0.45)
        ax.axvline(tr_min, color="#aa3333", linestyle="--", lw=1.0)
        ax.axvline(tr_max, color="#aa3333", linestyle="--", lw=1.0)
        ax.axvline(te_min, color="#222222", linestyle=":", lw=1.1, label="실제 Test min/max")
        ax.axvline(te_max, color="#222222", linestyle=":", lw=1.1)
        for mname in ["baseline_logreg", "lightgbm", "catboost", "random_forest"]:
            col_p = f"prob_{mname}"
            if col_p in sub.columns:
                ax.plot(xs, sub[col_p], marker="o", markersize=3.5, lw=1.9, color=palette[mname], label=labels_kr[mname])
        ax.set_title(f"{feat} (합성 경계 프로브: 타 변수 중앙값/최빈값 고정)", fontsize=10.5)
        ax.set_xlabel(feat, fontsize=9.5)
        ax.set_ylabel("예측 퇴사 확률", fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=7.8)
    for ax in axes_arr[n_pf:]:
        ax.axis("off")
    fig.suptitle("모델별 구조적 외삽 반응 비교 (주의: 붉은 영역은 실제 Test 유무와 무관한 이론적 구조 테스트)", fontsize=12.6, y=1.01)
    fig.tight_layout()
    p = plots_dir / "07_extrapolation_boundary_probe.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["07_extrapolation_boundary_probe"] = str(p)

    # 8. 주요 수치형 구간(꼬리 포함) Validation ROC-AUC
    tail_feats = ["burnout_score", "engagement_score", "manager_support_score", "perceived_ai_job_risk"]
    tail_feats = [f for f in tail_feats if f in num_bin_df["feature"].unique()]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    for ax, feat in zip(axes.ravel(), tail_feats):
        sub = num_bin_df[(num_bin_df["feature"] == feat) & (num_bin_df["bin_scheme"] == "tail_percentile")]
        order = ["< P01", "P01~P05", "P05~P95", "P95~P99", "> P99"]
        sub = sub.set_index("bin_label").reindex([o for o in order if o in set(sub["bin_label"])]).reset_index()
        x_b = np.arange(len(sub))
        for mname in ["baseline_logreg", "lightgbm", "catboost", "random_forest"]:
            ax.plot(x_b, sub[f"auc_{mname}"], marker="o", lw=1.9, color=palette[mname], label=labels_kr[mname])
        xt = [f"{r['bin_label']}\n(n={int(r['n_samples']):,})" for _, r in sub.iterrows()]
        ax.set_xticks(x_b, xt, fontsize=8.4)
        ax.set_title(f"{feat} 꼬리 구간별 Validation ROC-AUC", fontsize=11)
        ax.set_ylabel("ROC-AUC", fontsize=9.8)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8.2)
    fig.suptitle("주요 수치형 변수 분위수 꼬리 구간별 모델 성능 비교 (Validation)", fontsize=13, y=1.01)
    fig.tight_layout()
    p = plots_dir / "08_numeric_bin_auc_comparison.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["08_numeric_bin_auc_comparison"] = str(p)

    # 9. 주요 범주형 변수별 Validation ROC-AUC
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))
    dept_sub = cat_perf_df[cat_perf_df["feature"] == "department"].sort_values("auc_catboost", ascending=True)
    y_d = np.arange(len(dept_sub))
    for off, mname in [(-0.27, "baseline_logreg"), (-0.09, "lightgbm"), (0.09, "catboost"), (0.27, "random_forest")]:
        axes[0].barh(y_d + off, dept_sub[f"auc_{mname}"], height=0.17, color=palette[mname], label=labels_kr[mname])
    axes[0].set_yticks(y_d, [f"{r['category']} (n={int(r['val_count']):,})" for _, r in dept_sub.iterrows()], fontsize=8.8)
    valid_d = dept_sub[[f"auc_{m}" for m in ("baseline_logreg", "lightgbm", "catboost", "random_forest")]].to_numpy(dtype=float)
    axes[0].set_xlim(max(0.5, float(np.nanmin(valid_d)) - 0.015), float(np.nanmax(valid_d)) + 0.01)
    axes[0].set_xlabel("Validation ROC-AUC", fontsize=10)
    axes[0].set_title("부서(department)별 Validation ROC-AUC", fontsize=11.5)
    axes[0].legend(loc="lower right", fontsize=8.3)
    axes[0].grid(axis="x", alpha=0.25)

    wm_sub = cat_perf_df[cat_perf_df["feature"] == "work_mode"].sort_values("auc_catboost", ascending=True)
    y_w = np.arange(len(wm_sub))
    for off, mname in [(-0.27, "baseline_logreg"), (-0.09, "lightgbm"), (0.09, "catboost"), (0.27, "random_forest")]:
        axes[1].barh(y_w + off, wm_sub[f"auc_{mname}"], height=0.17, color=palette[mname], label=labels_kr[mname])
    axes[1].set_yticks(y_w, [f"{r['category']} (n={int(r['val_count']):,})" for _, r in wm_sub.iterrows()], fontsize=9.5)
    valid_w = wm_sub[[f"auc_{m}" for m in ("baseline_logreg", "lightgbm", "catboost", "random_forest")]].to_numpy(dtype=float)
    axes[1].set_xlim(max(0.5, float(np.nanmin(valid_w)) - 0.015), float(np.nanmax(valid_w)) + 0.01)
    axes[1].set_xlabel("Validation ROC-AUC", fontsize=10)
    axes[1].set_title("근무 형태(work_mode)별 Validation ROC-AUC", fontsize=11.5)
    axes[1].legend(loc="lower right", fontsize=8.3)
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("주요 범주형 변수 그룹별 Validation ROC-AUC 비교", fontsize=13, y=1.01)
    fig.tight_layout()
    p = plots_dir / "09_categorical_group_auc_comparison.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["09_categorical_group_auc_comparison"] = str(p)

    # 10. 모델별 Validation vs Test 예측 확률 분포 비교 & ROC 곡선
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.8))
    for mname in ["baseline_logreg", "lightgbm", "catboost", "random_forest"]:
        fpr, tpr, _ = roc_curve(y_val, val_preds[mname])
        auc_v = roc_auc_score(y_val, val_preds[mname])
        axes[0].plot(fpr, tpr, lw=1.9, color=palette[mname], label=f"{labels_kr[mname]} ({auc_v:.5f})")
    axes[0].plot([0, 1], [0, 1], color="#888888", linestyle="--", lw=1.0, label="무작위 기준선")
    axes[0].set_title("Validation ROC 곡선 비교", fontsize=11.8)
    axes[0].set_xlabel("위양성률 (FPR)", fontsize=10)
    axes[0].set_ylabel("진양성률 (TPR / Recall)", fontsize=10)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8.8)

    bins_vt = np.linspace(0.0, 1.0, 41)
    for mname in ["lightgbm", "catboost", "random_forest"]:
        axes[1].hist(val_preds[mname], bins=bins_vt, density=True, histtype="step", lw=1.8, linestyle="-", color=palette[mname], label=f"{labels_kr[mname]} (Val)")
        if mname in test_preds:
            axes[1].hist(test_preds[mname], bins=bins_vt, density=True, histtype="step", lw=1.8, linestyle="--", color=palette[mname], label=f"{labels_kr[mname]} (Test)")
    axes[1].set_title("Validation(실선) vs Test(점선) 예측 확률 밀도 비교", fontsize=11.8)
    axes[1].set_xlabel("예측 퇴사 확률 P(Yes)", fontsize=10)
    axes[1].set_ylabel("확률 밀도", fontsize=10)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=8.2)

    fig.suptitle("ROC 곡선 및 Validation vs Test 예측 확률 분포 비교", fontsize=13, y=1.01)
    fig.tight_layout()
    p = plots_dir / "10_inter_model_diff_and_val_test_probs.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["10_inter_model_diff_and_val_test_probs"] = str(p)

    print(f"  • 한글 시각화 10종 생성 완료 (폰트: {selected_font})")
    return {"selected_korean_font": selected_font, "plot_paths": paths}


# ---------------------------------------------------------------------------
# 5. 메인 실행
# ---------------------------------------------------------------------------
def main() -> None:
    total_start = time.perf_counter()
    cfg = get_default_config()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = cfg.output.experiments_root / f"nonlinear_comparison_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dist_dir = out_dir / "train_test_distribution"
    sub_dir = out_dir / "subgroup_analysis"

    print("=" * 78)
    print(f"비선형 모델 3종 비교 및 일반화 안정성 분석 시작 | 출력: {out_dir}")
    print("=" * 78)

    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "catboost": catboost.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }

    # -----------------------------------------------------------------------
    # 1. 기존 Baseline 및 Diagnostic 기록 확인
    # -----------------------------------------------------------------------
    baseline_dir = cfg.output.experiments_root / "01_logreg_baseline" / "exp_20261220_171111_logreg_baseline_34c42e"
    diag_json_path = cfg.output.experiments_root / "02_diagnostic_suite" / "diagnostic_results.json"
    if not baseline_dir.exists():
        raise FileNotFoundError(f"기존 Baseline 디렉터리 없음: {baseline_dir}")
    if not diag_json_path.exists():
        raise FileNotFoundError(f"기존 진단 스위트 결과 없음: {diag_json_path}")

    base_record = json.loads((baseline_dir / "experiment_record.json").read_text(encoding="utf-8"))
    base_pipe = joblib.load(baseline_dir / "model_pipeline.joblib")
    base_pred_df = pd.read_csv(baseline_dir / "validation_predictions.csv")
    diag_data = json.loads(diag_json_path.read_text(encoding="utf-8"))
    diag_map = {r["experiment_id"]: r for r in diag_data["experiments_table"]}
    ref_histgb = diag_map["EXP-2B"]
    ref_lgb_diag = diag_map["EXP-2C"]

    # -----------------------------------------------------------------------
    # 2. 데이터 로드 및 검증 + 동일 Stratified 분할
    # -----------------------------------------------------------------------
    print("\n[준비] 데이터 로드, 스키마 검증, 동일 Stratified 80:20 분할")
    validate_data_path(cfg.data.train_path, "Train 로드")
    validate_data_path(cfg.data.test_path, "Test 로드")
    df_train_full = pd.read_csv(cfg.data.train_path)
    df_test = pd.read_csv(cfg.data.test_path)

    validate_schema(df_train_full, cfg.data.expected_columns, cfg.data.id_col, cfg.data.target_col, "Train 스키마")
    test_expected_cols = tuple(c for c in cfg.data.expected_columns if c != cfg.data.target_col)
    test_missing_cols = sorted(set(test_expected_cols) - set(df_test.columns))
    test_unexpected_cols = sorted(set(df_test.columns) - set(test_expected_cols))
    if test_missing_cols or test_unexpected_cols:
        raise RuntimeError(f"Test 스키마 불일치: missing={test_missing_cols}, unexpected={test_unexpected_cols}")

    numeric_cols, categorical_cols, bool_cols = split_feature_types(
        df_train_full,
        cfg.data.id_col,
        cfg.data.target_col,
        treat_bool_as_categorical=cfg.preprocessing.treat_bool_as_categorical,
    )
    feature_cols = numeric_cols + categorical_cols
    y_all, target_info = encode_and_validate_target(df_train_full[cfg.data.target_col], cfg.data.target_mapping)
    id_train_all = df_train_full[cfg.data.id_col].to_numpy(dtype=np.int64, copy=True)
    id_test = df_test[cfg.data.id_col].to_numpy(dtype=np.int64, copy=True)

    train_test_id_overlap = int(len(np.intersect1d(id_train_all, id_test)))
    test_missing_total = int(df_test.isna().sum().sum())
    test_dup_full = int(df_test.duplicated().sum())
    test_dup_no_id = int(df_test.duplicated(subset=[c for c in df_test.columns if c != cfg.data.id_col]).sum())

    X_train, X_val, y_train, y_val, id_tr_split, id_val = train_test_split(
        df_train_full[feature_cols],
        y_all,
        id_train_all,
        test_size=cfg.split.val_size,
        random_state=cfg.split.random_state,
        stratify=y_all if cfg.split.stratify else None,
    )
    X_test_raw = df_test[feature_cols]

    # Baseline 분할·레이블·예측 정합성 재검증
    assert np.array_equal(base_pred_df["id"].to_numpy(dtype=np.int64), id_val), "Baseline ID 순서 불일치!"
    assert np.array_equal(base_pred_df["y_true"].to_numpy(dtype=np.int64), y_val), "Baseline y_true 불일치!"
    base_val_prob = base_pred_df["y_prob"].to_numpy(dtype=np.float64)
    base_train_prob = base_pipe.predict_proba(X_train)[:, 1]
    base_test_prob = base_pipe.predict_proba(X_test_raw)[:, 1]
    base_val_metrics = _compute_all_metrics(y_val, base_val_prob)
    base_train_metrics = _compute_all_metrics(y_train, base_train_prob)

    print(f"  • Train 전체: {len(df_train_full):,}행 | Test 전체: {len(df_test):,}행 | ID 중복(Train∩Test): {train_test_id_overlap}건")
    print(f"  • Split: X_train={len(X_train):,} (Yes={int(y_train.sum()):,}, {y_train.mean()*100:.4f}%), "
          f"X_val={len(X_val):,} (Yes={int(y_val.sum()):,}, {y_val.mean()*100:.4f}%)")
    print(f"  • Test 품질: 결측치={test_missing_total}건, 중복(전체/id제외)={test_dup_full}/{test_dup_no_id}건")
    print(f"  • 기존 Baseline 재검증: Val AUC={base_val_metrics['roc_auc']:.6f} (기록={base_record['metrics']['roc_auc']:.6f}), "
          f"Train AUC={base_train_metrics['roc_auc']:.6f}")

    # -----------------------------------------------------------------------
    # 3. Train-Test 분포 차이 분석
    # -----------------------------------------------------------------------
    dist_summary = analyze_train_test_distribution(
        df_train_full=df_train_full,
        df_test=df_test,
        X_train_split=X_train,
        X_val_split=X_val,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        out_dir=dist_dir,
    )
    # 원본 대용량 DataFrame 해제
    del df_train_full, df_test

    val_preds: Dict[str, np.ndarray] = {"baseline_logreg": base_val_prob}
    test_preds: Dict[str, np.ndarray] = {"baseline_logreg": base_test_prob}
    imp_maps: Dict[str, pd.DataFrame] = {}
    model_records: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []

    comparison_rows.append(
        {
            "model_key": "baseline_logreg",
            "display_name": "Logistic Regression\n(기존 Baseline)",
            "source": "기존 기록 재검증 (exp_20261220_171111_logreg_baseline_34c42e)",
            "train_roc_auc": base_train_metrics["roc_auc"],
            "val_roc_auc": base_val_metrics["roc_auc"],
            "auc_gap_train_minus_val": base_train_metrics["roc_auc"] - base_val_metrics["roc_auc"],
            "delta_val_auc_vs_logreg": 0.0,
            "val_pr_auc": base_val_metrics["pr_auc"],
            "val_log_loss": base_val_metrics["log_loss"],
            "train_log_loss": base_train_metrics["log_loss"],
            "val_brier": base_val_metrics["brier_score"],
            "val_accuracy": base_val_metrics["accuracy"],
            "val_precision": base_val_metrics["precision"],
            "val_recall": base_val_metrics["recall"],
            "val_f1": base_val_metrics["f1"],
            "train_accuracy": base_train_metrics["accuracy"],
            "train_precision": base_train_metrics["precision"],
            "train_recall": base_train_metrics["recall"],
            "train_f1": base_train_metrics["f1"],
            "fit_sec": float(base_record["timings"]["model_fit_sec"]),
            "val_pred_sec": float(base_record["timings"]["predict_sec"]),
            "model_size_mb": _file_size_mb(baseline_dir / "model_pipeline.joblib"),
        }
    )
    comparison_rows.append(
        {
            "model_key": "histgb_ref",
            "display_name": "HistGradientBoosting\n(기존 진단 참고)",
            "source": "기존 진단 스위트 참고 (EXP-2B, 모델 미저장)",
            "train_roc_auc": None,
            "val_roc_auc": float(ref_histgb["roc_auc"]),
            "auc_gap_train_minus_val": None,
            "delta_val_auc_vs_logreg": float(ref_histgb["roc_auc"]) - base_val_metrics["roc_auc"],
            "val_pr_auc": float(ref_histgb["pr_auc"]),
            "val_log_loss": float(ref_histgb["log_loss"]),
            "train_log_loss": None,
            "val_brier": float(ref_histgb["brier_score"]),
            "val_accuracy": float(ref_histgb["accuracy"]),
            "val_precision": float(ref_histgb["precision"]),
            "val_recall": float(ref_histgb["recall"]),
            "val_f1": float(ref_histgb["f1"]),
            "train_accuracy": None,
            "train_precision": None,
            "train_recall": None,
            "train_f1": None,
            "fit_sec": float(ref_histgb["fit_sec"]),
            "val_pred_sec": None,
            "model_size_mb": None,
        }
    )

    # -----------------------------------------------------------------------
    # 4. 모델 1: LightGBM
    # -----------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("[모델 1/3] LightGBM 학습 및 관측")
    lgb_dir = out_dir / "lightgbm"
    lgb_dir.mkdir(parents=True, exist_ok=True)
    lgb_warnings: List[Dict[str, Any]] = []

    t_prep = time.perf_counter()
    X_tr_lgb = X_train.copy()
    X_va_lgb = X_val.copy()
    X_te_lgb = X_test_raw.copy()
    lgb_cat_levels: Dict[str, List[Any]] = {}
    for c in categorical_cols:
        cats = pd.Categorical(X_tr_lgb[c]).categories
        lgb_cat_levels[c] = [str(v) for v in cats]
        X_tr_lgb[c] = pd.Categorical(X_tr_lgb[c], categories=cats)
        X_va_lgb[c] = pd.Categorical(X_va_lgb[c], categories=cats)
        X_te_lgb[c] = pd.Categorical(X_te_lgb[c], categories=cats)
    lgb_prep_sec = time.perf_counter() - t_prep

    lgb_params = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    lgb_model = lgb.LGBMClassifier(**lgb_params)

    t_fit = time.perf_counter()
    with warnings.catch_warnings(record=True) as w_lgb:
        warnings.simplefilter("always")
        # eval_set은 관측 전용으로만 전달하고 early_stopping 콜백은 사용하지 않음 (Validation 누수 없음)
        lgb_model.fit(
            X_tr_lgb,
            y_train,
            categorical_feature=categorical_cols,
            eval_set=[(X_tr_lgb, y_train), (X_va_lgb, y_val)],
            eval_names=["train", "val"],
            eval_metric=["auc", "binary_logloss"],
        )
    lgb_fit_sec = time.perf_counter() - t_fit
    _record_warnings(w_lgb, "LightGBM fit", lgb_warnings)

    t_p_tr = time.perf_counter()
    lgb_tr_prob = lgb_model.predict_proba(X_tr_lgb)[:, 1]
    lgb_tr_pred_sec = time.perf_counter() - t_p_tr

    t_p_va = time.perf_counter()
    lgb_va_prob = lgb_model.predict_proba(X_va_lgb)[:, 1]
    lgb_va_pred_sec = time.perf_counter() - t_p_va

    t_p_te = time.perf_counter()
    lgb_te_prob = lgb_model.predict_proba(X_te_lgb)[:, 1]
    lgb_te_pred_sec = time.perf_counter() - t_p_te

    validate_predictions(y_val, lgb_va_prob, (lgb_va_prob >= 0.5).astype(np.int64), lgb_model.classes_, stage="LightGBM Val 예측 검증")
    lgb_tr_metrics = _compute_all_metrics(y_train, lgb_tr_prob)
    lgb_va_metrics = _compute_all_metrics(y_val, lgb_va_prob)

    evals_lgb = lgb_model.evals_result_
    hist_lgb = pd.DataFrame(
        {
            "step": np.arange(1, lgb_params["n_estimators"] + 1),
            "train_auc": evals_lgb["train"]["auc"],
            "val_auc": evals_lgb["val"]["auc"],
            "train_logloss": evals_lgb["train"]["binary_logloss"],
            "val_logloss": evals_lgb["val"]["binary_logloss"],
        }
    )
    hist_lgb["auc_gap"] = hist_lgb["train_auc"] - hist_lgb["val_auc"]
    hist_lgb.to_csv(lgb_dir / "training_history.csv", index=False, encoding="utf-8-sig")

    lgb_best_auc_row = hist_lgb.loc[hist_lgb["val_auc"].idxmax()]
    lgb_best_ll_row = hist_lgb.loc[hist_lgb["val_logloss"].idxmin()]

    # Feature importance (split & gain)
    lgb_imp_split = lgb_model.booster_.feature_importance(importance_type="split")
    lgb_imp_gain = lgb_model.booster_.feature_importance(importance_type="gain")
    lgb_imp_df = pd.DataFrame(
        {
            "original_feature": feature_cols,
            "feature_type": ["numeric" if c in numeric_cols else ("bool" if c in bool_cols else "categorical") for c in feature_cols],
            "importance_split": lgb_imp_split,
            "importance_gain": lgb_imp_gain,
            "importance_share": lgb_imp_split / max(float(lgb_imp_split.sum()), 1.0),
            "gain_share": lgb_imp_gain / max(float(lgb_imp_gain.sum()), 1.0),
        }
    ).sort_values("importance_gain", ascending=False).reset_index(drop=True)
    lgb_imp_df.to_csv(lgb_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    imp_maps["lightgbm"] = lgb_imp_df

    # 저장
    joblib.dump(lgb_model, lgb_dir / "model.joblib")
    lgb_model.booster_.save_model(str(lgb_dir / "model.txt"))
    pd.DataFrame({"id": id_val, "y_true": y_val, "y_prob": lgb_va_prob, "y_pred": (lgb_va_prob >= 0.5).astype(np.int64)}).to_csv(
        lgb_dir / "validation_predictions.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame({"id": id_test, "y_prob": lgb_te_prob}).to_csv(
        lgb_dir / "test_predictions.csv", index=False, encoding="utf-8"
    )

    lgb_obs = {
        "stopping_condition": f"n_estimators={lgb_params['n_estimators']} 도달",
        "early_stopping_enabled": False,
        "early_stopping_note": "Validation 누수를 방지하기 위해 early stopping 미사용. eval_set은 반복별 지표 관측 전용.",
        "n_trees_built": int(lgb_model.booster_.num_trees()),
        "observed_best_val_auc_step": int(lgb_best_auc_row["step"]),
        "observed_best_val_auc": float(lgb_best_auc_row["val_auc"]),
        "observed_best_val_auc_train_auc": float(lgb_best_auc_row["train_auc"]),
        "final_val_minus_best_val_auc": float(lgb_va_metrics["roc_auc"] - lgb_best_auc_row["val_auc"]),
        "observed_best_val_logloss_step": int(lgb_best_ll_row["step"]),
        "observed_best_val_logloss": float(lgb_best_ll_row["val_logloss"]),
        "parity_with_exp2c_val_auc": float(lgb_va_metrics["roc_auc"] - float(ref_lgb_diag["roc_auc"])),
        "observable_items": ["iteration별 train/val AUC", "iteration별 train/val binary_logloss", "split/gain feature importance", "총 트리 수", "warnings"],
        "not_observable_items": ["개별 샘플 수준 leaf-wise 분할 이력 전체", "조기 종료 미사용으로 인한 최적 수렴점 이후 추가 학습분 (단, 곡선상 최고점은 관측 가능)"],
    }

    lgb_record = {
        "experiment_id": f"exp_{ts}_lightgbm",
        "model_key": "lightgbm",
        "model_name": "LGBMClassifier",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "environment": env_info,
        "split_config": {"val_size": cfg.split.val_size, "random_state": cfg.split.random_state, "stratify": cfg.split.stratify},
        "preprocessing": {
            "numeric": "원본 수치형 20개 유지 (scaling 미적용 — 트리 분할은 단조 변환 불변)",
            "categorical": "범주형 6개 + bool(uses_ai_tools_at_work) 1개를 Train 기준 categories의 pandas.Categorical로 변환, LightGBM 네이티브 범주 분할 사용",
            "categories_fit_on_train": lgb_cat_levels,
            "final_input_columns": len(feature_cols),
        },
        "hyperparameters": lgb_params,
        "hyperparameters_full": lgb_model.get_params(),
        "timings": {
            "preprocessing_sec": round(lgb_prep_sec, 4),
            "fit_sec": round(lgb_fit_sec, 4),
            "train_predict_sec": round(lgb_tr_pred_sec, 4),
            "val_predict_sec": round(lgb_va_pred_sec, 4),
            "test_predict_sec": round(lgb_te_pred_sec, 4),
        },
        "model_size_mb": _file_size_mb(lgb_dir / "model.joblib"),
        "model_txt_size_mb": _file_size_mb(lgb_dir / "model.txt"),
        "train_metrics": lgb_tr_metrics,
        "val_metrics": lgb_va_metrics,
        "overfitting_gap": {
            "roc_auc_train_minus_val": lgb_tr_metrics["roc_auc"] - lgb_va_metrics["roc_auc"],
            "log_loss_val_minus_train": lgb_va_metrics["log_loss"] - lgb_tr_metrics["log_loss"],
            "f1_train_minus_val": lgb_tr_metrics["f1"] - lgb_va_metrics["f1"],
            "accuracy_train_minus_val": lgb_tr_metrics["accuracy"] - lgb_va_metrics["accuracy"],
        },
        "training_observability": lgb_obs,
        "warnings": lgb_warnings,
    }
    save_json(lgb_record, lgb_dir / "experiment_record.json")
    model_records["lightgbm"] = lgb_record
    val_preds["lightgbm"] = lgb_va_prob
    test_preds["lightgbm"] = lgb_te_prob
    comparison_rows.append(
        {
            "model_key": "lightgbm",
            "display_name": "LightGBM\n(신규 통제 실행)",
            "source": lgb_record["experiment_id"],
            "train_roc_auc": lgb_tr_metrics["roc_auc"],
            "val_roc_auc": lgb_va_metrics["roc_auc"],
            "auc_gap_train_minus_val": lgb_tr_metrics["roc_auc"] - lgb_va_metrics["roc_auc"],
            "delta_val_auc_vs_logreg": lgb_va_metrics["roc_auc"] - base_val_metrics["roc_auc"],
            "val_pr_auc": lgb_va_metrics["pr_auc"],
            "val_log_loss": lgb_va_metrics["log_loss"],
            "train_log_loss": lgb_tr_metrics["log_loss"],
            "val_brier": lgb_va_metrics["brier_score"],
            "val_accuracy": lgb_va_metrics["accuracy"],
            "val_precision": lgb_va_metrics["precision"],
            "val_recall": lgb_va_metrics["recall"],
            "val_f1": lgb_va_metrics["f1"],
            "train_accuracy": lgb_tr_metrics["accuracy"],
            "train_precision": lgb_tr_metrics["precision"],
            "train_recall": lgb_tr_metrics["recall"],
            "train_f1": lgb_tr_metrics["f1"],
            "fit_sec": round(lgb_fit_sec, 4),
            "val_pred_sec": round(lgb_va_pred_sec, 4),
            "model_size_mb": lgb_record["model_size_mb"],
        }
    )
    print(f"  • Train AUC={lgb_tr_metrics['roc_auc']:.6f} | Val AUC={lgb_va_metrics['roc_auc']:.6f} "
          f"(gap={lgb_tr_metrics['roc_auc']-lgb_va_metrics['roc_auc']:+.6f}, "
          f"EXP-2C 차이={lgb_obs['parity_with_exp2c_val_auc']:+.6f})")
    print(f"  • Val 곡선 최고: step={lgb_obs['observed_best_val_auc_step']}, AUC={lgb_obs['observed_best_val_auc']:.6f} | "
          f"fit={lgb_fit_sec:.2f}s | pred_val={lgb_va_pred_sec:.2f}s | size={lgb_record['model_size_mb']:.2f}MB | warn={len(lgb_warnings)}")
    del X_tr_lgb, X_va_lgb, X_te_lgb

    # -----------------------------------------------------------------------
    # 5. 모델 2: CatBoost
    # -----------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("[모델 2/3] CatBoost 학습 및 관측")
    cb_dir = out_dir / "catboost"
    cb_dir.mkdir(parents=True, exist_ok=True)
    cb_warnings: List[Dict[str, Any]] = []

    t_prep = time.perf_counter()
    X_tr_cb = X_train.copy()
    X_va_cb = X_val.copy()
    X_te_cb = X_test_raw.copy()
    for c in categorical_cols:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)
    pool_tr = Pool(X_tr_cb, y_train, cat_features=categorical_cols)
    pool_va = Pool(X_va_cb, y_val, cat_features=categorical_cols)
    pool_te = Pool(X_te_cb, cat_features=categorical_cols)
    cb_prep_sec = time.perf_counter() - t_prep

    cb_params = {
        "iterations": 500,
        "learning_rate": 0.05,
        "depth": 6,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "use_best_model": False,
        "random_seed": 42,
        "thread_count": -1,
        "allow_writing_files": False,
        "verbose": False,
    }
    cb_model = CatBoostClassifier(**cb_params)

    t_fit = time.perf_counter()
    with warnings.catch_warnings(record=True) as w_cb:
        warnings.simplefilter("always")
        # early_stopping 및 use_best_model=False로 Validation 누수 없음
        cb_model.fit(pool_tr)
    cb_fit_sec = time.perf_counter() - t_fit
    _record_warnings(w_cb, "CatBoost fit", cb_warnings)

    t_p_tr = time.perf_counter()
    cb_tr_prob = cb_model.predict_proba(pool_tr)[:, 1]
    cb_tr_pred_sec = time.perf_counter() - t_p_tr

    t_p_va = time.perf_counter()
    cb_va_prob = cb_model.predict_proba(pool_va)[:, 1]
    cb_va_pred_sec = time.perf_counter() - t_p_va

    t_p_te = time.perf_counter()
    cb_te_prob = cb_model.predict_proba(pool_te)[:, 1]
    cb_te_pred_sec = time.perf_counter() - t_p_te

    validate_predictions(y_val, cb_va_prob, (cb_va_prob >= 0.5).astype(np.int64), np.array([0, 1]), stage="CatBoost Val 예측 검증")
    cb_tr_metrics = _compute_all_metrics(y_train, cb_tr_prob)
    cb_va_metrics = _compute_all_metrics(y_val, cb_va_prob)

    # 학습 곡선 관측: staged_predict_proba로 Train/Val 동일 sklearn 지표 측정
    print("  • CatBoost Train/Val 학습 곡선 관측 중 (eval_period=25)...")
    t_curve = time.perf_counter()
    cb_steps: List[int] = []
    cb_tr_aucs: List[float] = []
    cb_tr_lls: List[float] = []
    cb_va_aucs: List[float] = []
    cb_va_lls: List[float] = []
    n_iter_cb = cb_params["iterations"]
    eval_period = 25
    for idx_step, (ptr, pva) in enumerate(
        zip(
            cb_model.staged_predict_proba(pool_tr, eval_period=eval_period),
            cb_model.staged_predict_proba(pool_va, eval_period=eval_period),
        )
    ):
        step_num = min((idx_step + 1) * eval_period, n_iter_cb)
        if idx_step == 0:
            # CatBoost staged_predict_proba(eval_period=k) emits tree counts k, 2k, ..., ntree_end (or includes 1..k depending on version)
            pass
        cb_steps.append(step_num)
        p_t = np.clip(ptr[:, 1], 1e-15, 1.0 - 1e-15)
        p_v = np.clip(pva[:, 1], 1e-15, 1.0 - 1e-15)
        cb_tr_aucs.append(float(roc_auc_score(y_train, p_t)))
        cb_tr_lls.append(float(log_loss(y_train, p_t)))
        cb_va_aucs.append(float(roc_auc_score(y_val, p_v)))
        cb_va_lls.append(float(log_loss(y_val, p_v)))
    # 마지막 스텝이 실제 최종 예측과 일치하도록 보정 확인
    actual_steps = list(range(1, n_iter_cb + 1, eval_period))
    if actual_steps[-1] != n_iter_cb:
        actual_steps.append(n_iter_cb)
    if len(actual_steps) == len(cb_steps):
        cb_steps = actual_steps
    elif len(cb_steps) == n_iter_cb // eval_period:
        cb_steps = [i * eval_period for i in range(1, len(cb_steps) + 1)]
    # Ensure final row matches final model exactly
    if cb_steps[-1] != n_iter_cb or abs(cb_va_aucs[-1] - cb_va_metrics["roc_auc"]) > 1e-9:
        cb_steps.append(n_iter_cb)
        cb_tr_aucs.append(cb_tr_metrics["roc_auc"])
        cb_tr_lls.append(cb_tr_metrics["log_loss"])
        cb_va_aucs.append(cb_va_metrics["roc_auc"])
        cb_va_lls.append(cb_va_metrics["log_loss"])

    hist_cb = pd.DataFrame(
        {
            "step": cb_steps,
            "train_auc": cb_tr_aucs,
            "val_auc": cb_va_aucs,
            "train_logloss": cb_tr_lls,
            "val_logloss": cb_va_lls,
        }
    )
    hist_cb["auc_gap"] = hist_cb["train_auc"] - hist_cb["val_auc"]
    hist_cb.to_csv(cb_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    cb_curve_sec = time.perf_counter() - t_curve

    cb_best_auc_row = hist_cb.loc[hist_cb["val_auc"].idxmax()]
    cb_best_ll_row = hist_cb.loc[hist_cb["val_logloss"].idxmin()]

    cb_imp = cb_model.get_feature_importance(type="PredictionValuesChange")
    cb_imp_df = pd.DataFrame(
        {
            "original_feature": feature_cols,
            "feature_type": ["numeric" if c in numeric_cols else ("bool" if c in bool_cols else "categorical") for c in feature_cols],
            "importance_pvc": cb_imp,
            "importance_share": cb_imp / max(float(np.sum(cb_imp)), 1e-12),
        }
    ).sort_values("importance_pvc", ascending=False).reset_index(drop=True)
    cb_imp_df.to_csv(cb_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    imp_maps["catboost"] = cb_imp_df

    cb_model.save_model(str(cb_dir / "model.cbm"))
    pd.DataFrame({"id": id_val, "y_true": y_val, "y_prob": cb_va_prob, "y_pred": (cb_va_prob >= 0.5).astype(np.int64)}).to_csv(
        cb_dir / "validation_predictions.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame({"id": id_test, "y_prob": cb_te_prob}).to_csv(
        cb_dir / "test_predictions.csv", index=False, encoding="utf-8"
    )

    # CatBoost 내부 기본 파라미터(auto-set)도 기록
    cb_all_params = cb_model.get_all_params()
    cb_obs = {
        "stopping_condition": f"iterations={cb_params['iterations']} 도달",
        "early_stopping_enabled": False,
        "use_best_model": False,
        "early_stopping_note": "Validation 누수를 방지하기 위해 fit()에 eval_set을 전달하지 않았으며, 학습 완료 후 staged_predict_proba로 Train/Val 곡선을 사후 관측함.",
        "n_trees_built": int(cb_model.tree_count_),
        "curve_eval_period": eval_period,
        "curve_eval_sec": round(cb_curve_sec, 4),
        "observed_best_val_auc_step": int(cb_best_auc_row["step"]),
        "observed_best_val_auc": float(cb_best_auc_row["val_auc"]),
        "observed_best_val_auc_train_auc": float(cb_best_auc_row["train_auc"]),
        "final_val_minus_best_val_auc": float(cb_va_metrics["roc_auc"] - cb_best_auc_row["val_auc"]),
        "observed_best_val_logloss_step": int(cb_best_ll_row["step"]),
        "observed_best_val_logloss": float(cb_best_ll_row["val_logloss"]),
        "auto_cat_feature_params": {
            "one_hot_max_size": cb_all_params.get("one_hot_max_size"),
            "max_ctr_complexity": cb_all_params.get("max_ctr_complexity"),
            "grow_policy": cb_all_params.get("grow_policy"),
            "l2_leaf_reg": cb_all_params.get("l2_leaf_reg"),
            "random_strength": cb_all_params.get("random_strength"),
            "boosting_type": cb_all_params.get("boosting_type"),
            "border_count": cb_all_params.get("border_count"),
        },
        "observable_items": ["주기별(25 step) train/val ROC-AUC 및 Logloss", "PredictionValuesChange 중요도", "자동 설정된 CTR/OHE 내부 파라미터", "총 트리 수", "warnings"],
        "not_observable_items": ["fit() 도중 매 반복의 실시간 CTR 조합 생성 로그", "단일 조합별 target statistic 기여도 직접 출력"],
    }

    cb_record = {
        "experiment_id": f"exp_{ts}_catboost",
        "model_key": "catboost",
        "model_name": "CatBoostClassifier",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "environment": env_info,
        "split_config": {"val_size": cfg.split.val_size, "random_state": cfg.split.random_state, "stratify": cfg.split.stratify},
        "preprocessing": {
            "numeric": "원본 수치형 20개 유지",
            "categorical": "범주형 6개 + bool(uses_ai_tools_at_work) 1개를 문자열(str)로 변환하여 cat_features로 전달 (CatBoost 고유 Ordered Target Statistics 및 범주 조합 기능 유지)",
            "final_input_columns": len(feature_cols),
        },
        "hyperparameters": cb_params,
        "hyperparameters_all_resolved": cb_all_params,
        "timings": {
            "preprocessing_sec": round(cb_prep_sec, 4),
            "fit_sec": round(cb_fit_sec, 4),
            "train_predict_sec": round(cb_tr_pred_sec, 4),
            "val_predict_sec": round(cb_va_pred_sec, 4),
            "test_predict_sec": round(cb_te_pred_sec, 4),
            "curve_eval_sec": round(cb_curve_sec, 4),
        },
        "model_size_mb": _file_size_mb(cb_dir / "model.cbm"),
        "train_metrics": cb_tr_metrics,
        "val_metrics": cb_va_metrics,
        "overfitting_gap": {
            "roc_auc_train_minus_val": cb_tr_metrics["roc_auc"] - cb_va_metrics["roc_auc"],
            "log_loss_val_minus_train": cb_va_metrics["log_loss"] - cb_tr_metrics["log_loss"],
            "f1_train_minus_val": cb_tr_metrics["f1"] - cb_va_metrics["f1"],
            "accuracy_train_minus_val": cb_tr_metrics["accuracy"] - cb_va_metrics["accuracy"],
        },
        "training_observability": cb_obs,
        "warnings": cb_warnings,
    }
    save_json(cb_record, cb_dir / "experiment_record.json")
    model_records["catboost"] = cb_record
    val_preds["catboost"] = cb_va_prob
    test_preds["catboost"] = cb_te_prob
    comparison_rows.append(
        {
            "model_key": "catboost",
            "display_name": "CatBoost\n(신규 통제 실행)",
            "source": cb_record["experiment_id"],
            "train_roc_auc": cb_tr_metrics["roc_auc"],
            "val_roc_auc": cb_va_metrics["roc_auc"],
            "auc_gap_train_minus_val": cb_tr_metrics["roc_auc"] - cb_va_metrics["roc_auc"],
            "delta_val_auc_vs_logreg": cb_va_metrics["roc_auc"] - base_val_metrics["roc_auc"],
            "val_pr_auc": cb_va_metrics["pr_auc"],
            "val_log_loss": cb_va_metrics["log_loss"],
            "train_log_loss": cb_tr_metrics["log_loss"],
            "val_brier": cb_va_metrics["brier_score"],
            "val_accuracy": cb_va_metrics["accuracy"],
            "val_precision": cb_va_metrics["precision"],
            "val_recall": cb_va_metrics["recall"],
            "val_f1": cb_va_metrics["f1"],
            "train_accuracy": cb_tr_metrics["accuracy"],
            "train_precision": cb_tr_metrics["precision"],
            "train_recall": cb_tr_metrics["recall"],
            "train_f1": cb_tr_metrics["f1"],
            "fit_sec": round(cb_fit_sec, 4),
            "val_pred_sec": round(cb_va_pred_sec, 4),
            "model_size_mb": cb_record["model_size_mb"],
        }
    )
    print(f"  • Train AUC={cb_tr_metrics['roc_auc']:.6f} | Val AUC={cb_va_metrics['roc_auc']:.6f} "
          f"(gap={cb_tr_metrics['roc_auc']-cb_va_metrics['roc_auc']:+.6f})")
    print(f"  • Val 곡선 최고: step={cb_obs['observed_best_val_auc_step']}, AUC={cb_obs['observed_best_val_auc']:.6f} | "
          f"fit={cb_fit_sec:.2f}s | pred_val={cb_va_pred_sec:.2f}s | size={cb_record['model_size_mb']:.2f}MB | warn={len(cb_warnings)}")
    print(f"  • CatBoost 내부 자동 설정: {cb_obs['auto_cat_feature_params']}")
    del X_tr_cb, X_va_cb, X_te_cb, pool_tr, pool_va, pool_te

    # -----------------------------------------------------------------------
    # 6. 모델 3: Random Forest
    # -----------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("[모델 3/3] Random Forest 학습 및 관측")
    rf_dir = out_dir / "random_forest"
    rf_dir.mkdir(parents=True, exist_ok=True)
    rf_warnings: List[Dict[str, Any]] = []

    t_prep = time.perf_counter()
    ohe_rf = OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False)
    X_tr_cat_rf = ohe_rf.fit_transform(X_train[categorical_cols].astype(str)).astype(np.float32)
    X_va_cat_rf = ohe_rf.transform(X_val[categorical_cols].astype(str)).astype(np.float32)
    X_te_cat_rf = ohe_rf.transform(X_test_raw[categorical_cols].astype(str)).astype(np.float32)

    X_tr_rf = np.hstack([X_train[numeric_cols].to_numpy(dtype=np.float32), X_tr_cat_rf])
    X_va_rf = np.hstack([X_val[numeric_cols].to_numpy(dtype=np.float32), X_va_cat_rf])
    X_te_rf = np.hstack([X_test_raw[numeric_cols].to_numpy(dtype=np.float32), X_te_cat_rf])
    del X_tr_cat_rf, X_va_cat_rf, X_te_cat_rf

    ohe_names = list(ohe_rf.get_feature_names_out(categorical_cols))
    rf_feature_names = list(numeric_cols) + ohe_names
    rf_feature_orig_map: List[str] = list(numeric_cols)
    for idx_c, col in enumerate(categorical_cols):
        cats = ohe_rf.categories_[idx_c]
        rf_feature_orig_map.extend([col] * len(cats))
    rf_prep_sec = time.perf_counter() - t_prep

    rf_params = {
        "n_estimators": 200,
        "max_depth": 16,
        "min_samples_leaf": 10,
        "max_features": "sqrt",
        "bootstrap": True,
        "oob_score": True,
        "n_jobs": -1,
        "random_state": 42,
    }
    rf_model = RandomForestClassifier(**rf_params)

    t_fit = time.perf_counter()
    with warnings.catch_warnings(record=True) as w_rf:
        warnings.simplefilter("always")
        rf_model.fit(X_tr_rf, y_train)
    rf_fit_sec = time.perf_counter() - t_fit
    _record_warnings(w_rf, "RandomForest fit", rf_warnings)

    t_p_tr = time.perf_counter()
    rf_tr_prob = rf_model.predict_proba(X_tr_rf)[:, 1]
    rf_tr_pred_sec = time.perf_counter() - t_p_tr

    t_p_va = time.perf_counter()
    rf_va_prob = rf_model.predict_proba(X_va_rf)[:, 1]
    rf_va_pred_sec = time.perf_counter() - t_p_va

    t_p_te = time.perf_counter()
    rf_te_prob = rf_model.predict_proba(X_te_rf)[:, 1]
    rf_te_pred_sec = time.perf_counter() - t_p_te

    validate_predictions(y_val, rf_va_prob, (rf_va_prob >= 0.5).astype(np.int64), rf_model.classes_, stage="RandomForest Val 예측 검증")
    rf_tr_metrics = _compute_all_metrics(y_train, rf_tr_prob)
    rf_va_metrics = _compute_all_metrics(y_val, rf_va_prob)

    # OOB 지표
    oob_probs = rf_model.oob_decision_function_[:, 1]
    oob_valid_mask = ~np.isnan(oob_probs)
    oob_auc = float(roc_auc_score(y_train[oob_valid_mask], oob_probs[oob_valid_mask]))
    oob_ll = float(log_loss(y_train[oob_valid_mask], np.clip(oob_probs[oob_valid_mask], 1e-15, 1.0 - 1e-15)))

    # 트리 수 누적에 따른 배깅 수렴 곡선 관측
    print("  • Random Forest 앙상블 트리 수별(10, 25, 50, 100, 150, 200) 곡선 관측 중...")
    t_curve = time.perf_counter()
    rf_steps = [10, 25, 50, 100, 150, 200]
    cum_tr = np.zeros(len(y_train), dtype=np.float64)
    cum_va = np.zeros(len(y_val), dtype=np.float64)
    rf_hist_rows: List[Dict[str, Any]] = []
    step_set = set(rf_steps)
    for t_idx, est in enumerate(rf_model.estimators_, start=1):
        cum_tr += est.predict_proba(X_tr_rf)[:, 1]
        cum_va += est.predict_proba(X_va_rf)[:, 1]
        if t_idx in step_set:
            p_tr_k = np.clip(cum_tr / t_idx, 1e-15, 1.0 - 1e-15)
            p_va_k = np.clip(cum_va / t_idx, 1e-15, 1.0 - 1e-15)
            rf_hist_rows.append(
                {
                    "step": t_idx,
                    "train_auc": float(roc_auc_score(y_train, p_tr_k)),
                    "val_auc": float(roc_auc_score(y_val, p_va_k)),
                    "train_logloss": float(log_loss(y_train, p_tr_k)),
                    "val_logloss": float(log_loss(y_val, p_va_k)),
                    "oob_auc": oob_auc if t_idx == rf_params["n_estimators"] else None,
                }
            )
    hist_rf = pd.DataFrame(rf_hist_rows)
    hist_rf["auc_gap"] = hist_rf["train_auc"] - hist_rf["val_auc"]
    hist_rf.to_csv(rf_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    rf_curve_sec = time.perf_counter() - t_curve

    # 트리 깊이/노드 통계
    depths = [int(e.get_depth()) for e in rf_model.estimators_]
    leaves = [int(e.get_n_leaves()) for e in rf_model.estimators_]

    # Feature importance (인코딩 컬럼 단위 & 원본 변수 단위 합산)
    rf_imp_raw = rf_model.feature_importances_
    rf_imp_enc_df = pd.DataFrame(
        {
            "encoded_feature": rf_feature_names,
            "original_feature": rf_feature_orig_map,
            "importance_gini": rf_imp_raw,
        }
    ).sort_values("importance_gini", ascending=False).reset_index(drop=True)
    rf_imp_enc_df.to_csv(rf_dir / "feature_importance_encoded.csv", index=False, encoding="utf-8-sig")

    rf_imp_orig_df = (
        rf_imp_enc_df.groupby("original_feature", as_index=False)["importance_gini"]
        .sum()
        .assign(
            feature_type=lambda d: [
                "numeric" if c in numeric_cols else ("bool" if c in bool_cols else "categorical")
                for c in d["original_feature"]
            ]
        )
        .sort_values("importance_gini", ascending=False)
        .reset_index(drop=True)
    )
    rf_imp_orig_df["importance_share"] = rf_imp_orig_df["importance_gini"] / max(float(rf_imp_orig_df["importance_gini"].sum()), 1e-12)
    rf_imp_orig_df.to_csv(rf_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    imp_maps["random_forest"] = rf_imp_orig_df

    joblib.dump({"encoder": ohe_rf, "model": rf_model, "numeric_cols": numeric_cols, "categorical_cols": categorical_cols}, rf_dir / "model.joblib")
    pd.DataFrame({"id": id_val, "y_true": y_val, "y_prob": rf_va_prob, "y_pred": (rf_va_prob >= 0.5).astype(np.int64)}).to_csv(
        rf_dir / "validation_predictions.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame({"id": id_test, "y_prob": rf_te_prob}).to_csv(
        rf_dir / "test_predictions.csv", index=False, encoding="utf-8"
    )

    rf_obs = {
        "stopping_condition": f"n_estimators={rf_params['n_estimators']} 도달 (병렬 독립 트리 배깅)",
        "early_stopping_enabled": False,
        "early_stopping_note": "Random Forest는 순차 부스팅 모델이 아닌 독립 트리 배깅 모델이므로 부스팅 기반 early stopping 개념이 적용되지 않음.",
        "n_trees_built": len(rf_model.estimators_),
        "oob_score_accuracy": float(rf_model.oob_score_),
        "oob_roc_auc": oob_auc,
        "oob_log_loss": oob_ll,
        "oob_valid_samples": int(oob_valid_mask.sum()),
        "tree_depth_stats": {"min": min(depths), "mean": float(np.mean(depths)), "max": max(depths)},
        "tree_leaves_stats": {"min": min(leaves), "mean": float(np.mean(leaves)), "max": max(leaves)},
        "curve_eval_sec": round(rf_curve_sec, 4),
        "observable_items": ["OOB accuracy / ROC-AUC / LogLoss", "트리 수 누적(10~200)에 따른 train/val 배깅 수렴 곡선", "개별 트리 깊이·리프 수 분포", "Gini(MDI) 중요도", "warnings"],
        "not_observable_items": ["부스팅과 같은 반복별 잔차/그래디언트 감소 로그", "순차적 학습률 수렴 및 early stopping 시점"],
    }

    rf_record = {
        "experiment_id": f"exp_{ts}_random_forest",
        "model_key": "random_forest",
        "model_name": "RandomForestClassifier",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "environment": env_info,
        "split_config": {"val_size": cfg.split.val_size, "random_state": cfg.split.random_state, "stratify": cfg.split.stratify},
        "preprocessing": {
            "numeric": "원본 수치형 20개 유지 (float32 변환, scaling 미적용)",
            "categorical": "범주형 6개 + bool(uses_ai_tools_at_work) 1개를 OneHotEncoder(drop=None, handle_unknown='ignore', sparse_output=False)로 49개 더미 컬럼 변환 (Baseline의 drop='first'와 달리 트리 분할 대칭성을 위해 전체 범주 더미 유지)",
            "final_input_columns": int(X_tr_rf.shape[1]),
        },
        "hyperparameters": rf_params,
        "hyperparameters_note": "559,751행 대용량 데이터와 15.7GB RAM 환경을 고려한 사전 고정 초기 설정(max_depth=16, min_samples_leaf=10). Validation 기반 튜닝 없음.",
        "hyperparameters_full": rf_model.get_params(),
        "timings": {
            "preprocessing_sec": round(rf_prep_sec, 4),
            "fit_sec": round(rf_fit_sec, 4),
            "train_predict_sec": round(rf_tr_pred_sec, 4),
            "val_predict_sec": round(rf_va_pred_sec, 4),
            "test_predict_sec": round(rf_te_pred_sec, 4),
            "curve_eval_sec": round(rf_curve_sec, 4),
        },
        "model_size_mb": _file_size_mb(rf_dir / "model.joblib"),
        "train_metrics": rf_tr_metrics,
        "val_metrics": rf_va_metrics,
        "overfitting_gap": {
            "roc_auc_train_minus_val": rf_tr_metrics["roc_auc"] - rf_va_metrics["roc_auc"],
            "log_loss_val_minus_train": rf_va_metrics["log_loss"] - rf_tr_metrics["log_loss"],
            "f1_train_minus_val": rf_tr_metrics["f1"] - rf_va_metrics["f1"],
            "accuracy_train_minus_val": rf_tr_metrics["accuracy"] - rf_va_metrics["accuracy"],
        },
        "training_observability": rf_obs,
        "warnings": rf_warnings,
    }
    save_json(rf_record, rf_dir / "experiment_record.json")
    model_records["random_forest"] = rf_record
    val_preds["random_forest"] = rf_va_prob
    test_preds["random_forest"] = rf_te_prob
    comparison_rows.append(
        {
            "model_key": "random_forest",
            "display_name": "Random Forest\n(신규 통제 실행)",
            "source": rf_record["experiment_id"],
            "train_roc_auc": rf_tr_metrics["roc_auc"],
            "val_roc_auc": rf_va_metrics["roc_auc"],
            "auc_gap_train_minus_val": rf_tr_metrics["roc_auc"] - rf_va_metrics["roc_auc"],
            "delta_val_auc_vs_logreg": rf_va_metrics["roc_auc"] - base_val_metrics["roc_auc"],
            "val_pr_auc": rf_va_metrics["pr_auc"],
            "val_log_loss": rf_va_metrics["log_loss"],
            "train_log_loss": rf_tr_metrics["log_loss"],
            "val_brier": rf_va_metrics["brier_score"],
            "val_accuracy": rf_va_metrics["accuracy"],
            "val_precision": rf_va_metrics["precision"],
            "val_recall": rf_va_metrics["recall"],
            "val_f1": rf_va_metrics["f1"],
            "train_accuracy": rf_tr_metrics["accuracy"],
            "train_precision": rf_tr_metrics["precision"],
            "train_recall": rf_tr_metrics["recall"],
            "train_f1": rf_tr_metrics["f1"],
            "fit_sec": round(rf_fit_sec, 4),
            "val_pred_sec": round(rf_va_pred_sec, 4),
            "model_size_mb": rf_record["model_size_mb"],
        }
    )
    print(f"  • Train AUC={rf_tr_metrics['roc_auc']:.6f} | Val AUC={rf_va_metrics['roc_auc']:.6f} "
          f"(gap={rf_tr_metrics['roc_auc']-rf_va_metrics['roc_auc']:+.6f}) | OOB AUC={oob_auc:.6f}")
    print(f"  • 트리 깊이 mean={np.mean(depths):.1f}, max={max(depths)} | 리프 mean={np.mean(leaves):.1f} | "
          f"fit={rf_fit_sec:.2f}s | pred_val={rf_va_pred_sec:.2f}s | size={rf_record['model_size_mb']:.2f}MB | warn={len(rf_warnings)}")
    del X_tr_rf, X_va_rf, X_te_rf

    # -----------------------------------------------------------------------
    # 7. 구조적 외삽 경계 탐색 (Synthetic Boundary Probe)
    # -----------------------------------------------------------------------
    print("\n[분석 3] 구조적 외삽 경계 프로브 (합성 입력, 실제 Test와 분리)")
    def _pred_lgb_df(d: pd.DataFrame) -> np.ndarray:
        dc = d.copy()
        for c in categorical_cols:
            dc[c] = pd.Categorical(dc[c], categories=lgb_cat_levels[c]) if not pd.api.types.is_bool_dtype(X_train[c]) else pd.Categorical(dc[c], categories=pd.Categorical(X_train[c]).categories)
        return lgb_model.predict_proba(dc)[:, 1]

    def _pred_cb_df(d: pd.DataFrame) -> np.ndarray:
        dc = d.copy()
        for c in categorical_cols:
            dc[c] = dc[c].astype(str)
        return cb_model.predict_proba(Pool(dc, cat_features=categorical_cols))[:, 1]

    def _pred_rf_df(d: pd.DataFrame) -> np.ndarray:
        Xc = ohe_rf.transform(d[categorical_cols].astype(str)).astype(np.float32)
        Xm = np.hstack([d[numeric_cols].to_numpy(dtype=np.float32), Xc])
        return rf_model.predict_proba(Xm)[:, 1]

    probe_features = ["burnout_score", "engagement_score", "monthly_income", "years_since_promotion"]
    probe_df = run_boundary_extrapolation_probe(
        X_train_split=X_train,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        probe_features=probe_features,
        predict_fns={
            "baseline_logreg": lambda d: base_pipe.predict_proba(d)[:, 1],
            "lightgbm": _pred_lgb_df,
            "catboost": _pred_cb_df,
            "random_forest": _pred_rf_df,
        },
        out_dir=dist_dir,
    )

    # -----------------------------------------------------------------------
    # 8. 구간별·범주별 성능 및 모델 간 불일치, Paired Bootstrap
    # -----------------------------------------------------------------------
    key_numeric_cols = [
        "burnout_score",
        "engagement_score",
        "manager_support_score",
        "perceived_ai_job_risk",
        "years_since_promotion",
        "monthly_income",
        "overtime_hours_per_week",
        "age",
        "work_life_balance_score",
    ]
    sub_results = analyze_subgroups_and_agreements(
        X_val=X_val,
        y_val=y_val,
        val_preds=val_preds,
        test_preds=test_preds,
        X_train_split=X_train,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        key_numeric_cols=key_numeric_cols,
        out_dir=sub_dir,
        dist_dir=dist_dir,
    )

    # -----------------------------------------------------------------------
    # 9. 시각화 생성
    # -----------------------------------------------------------------------
    print("\n[시각화] 한국어 비교·진단 그래프 10종 생성")
    num_shift_df = pd.read_csv(dist_dir / "numeric_distribution_shift.csv")
    cat_summary_df = pd.read_csv(dist_dir / "categorical_summary.csv")
    plot_info = generate_all_plots(
        out_dir=out_dir,
        preferred_fonts=cfg.evaluation.preferred_korean_fonts,
        comparison_rows=comparison_rows,
        hist_lgb=hist_lgb,
        hist_cb=hist_cb,
        hist_rf=hist_rf,
        y_val=y_val,
        val_preds=val_preds,
        test_preds=test_preds,
        imp_maps=imp_maps,
        num_shift_df=num_shift_df,
        cat_summary_df=cat_summary_df,
        probe_df=probe_df,
        num_bin_df=sub_results["numeric_bin_df"],
        cat_perf_df=sub_results["cat_perf_df"],
        histgb_ref_auc=float(ref_histgb["roc_auc"]),
    )

    # -----------------------------------------------------------------------
    # 10. 요약 테이블 및 JSONL / JSON 저장
    # -----------------------------------------------------------------------
    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(out_dir / "comparison_table.csv", index=False, encoding="utf-8-sig")

    hist_jsonl = out_dir / "comparison_history.jsonl"
    with hist_jsonl.open("w", encoding="utf-8") as f:
        for mk in ("lightgbm", "catboost", "random_forest"):
            rec = model_records[mk]
            line = {
                "experiment_id": rec["experiment_id"],
                "timestamp": rec["timestamp"],
                "model_name": rec["model_name"],
                "val_roc_auc": rec["val_metrics"]["roc_auc"],
                "train_roc_auc": rec["train_metrics"]["roc_auc"],
                "val_log_loss": rec["val_metrics"]["log_loss"],
                "fit_sec": rec["timings"]["fit_sec"],
                "warning_count": len(rec["warnings"]),
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    summary = {
        "output_dir": str(out_dir),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_elapsed_sec": round(time.perf_counter() - total_start, 4),
        "environment": env_info,
        "data_integrity": {
            "train_rows": int(len(X_train) + len(X_val)),
            "train_split_rows": int(len(X_train)),
            "val_split_rows": int(len(X_val)),
            "test_rows": int(len(X_test_raw)),
            "train_test_id_overlap": train_test_id_overlap,
            "test_missing_total": test_missing_total,
            "test_dup_full": test_dup_full,
            "test_dup_no_id": test_dup_no_id,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "bool_cols": bool_cols,
            "target_info": target_info,
        },
        "existing_references": {
            "baseline_dir": str(baseline_dir),
            "baseline_recorded_auc": float(base_record["metrics"]["roc_auc"]),
            "baseline_recomputed_auc": float(base_val_metrics["roc_auc"]),
            "diagnostic_json": str(diag_json_path),
            "histgb_exp2b_auc": float(ref_histgb["roc_auc"]),
            "lightgbm_exp2c_auc": float(ref_lgb_diag["roc_auc"]),
            "poly2_exp2a_auc": float(diag_map["EXP-2A"]["roc_auc"]),
        },
        "comparison_table": comparison_rows,
        "distribution_shift_highlights": dist_summary,
        "paired_bootstrap": sub_results["bootstrap"],
        "inter_model_agreement": sub_results["agreement_rows"],
        "plots": plot_info,
    }
    save_json(summary, out_dir / "comparison_summary.json")

    print("\n" + "=" * 78)
    print(f"실험 완료 | 총 소요: {summary['total_elapsed_sec']:.2f}초 | 산출물: {out_dir}")
    print("=" * 78)
    print(
        comp_df[["model_key", "train_roc_auc", "val_roc_auc", "auc_gap_train_minus_val", "delta_val_auc_vs_logreg", "fit_sec", "model_size_mb"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
