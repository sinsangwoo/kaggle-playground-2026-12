"""실험 0~4 진단 스위트: '왜 우리 모델은 퇴사자를 잘 잡지 못하는가?'

기존 Baseline 산출물과 원본 데이터는 수정하지 않으며,
동일한 Stratified 80:20 분할(random_state=42) 위에서
실험 0(파이프라인 점검), 실험 1(학습 설정), 실험 2(모델 표현력 확장),
실험 3(복잡도 기여 판정), 실험 4(입력 정보량 진단)를 수행하고
experiments/diagnostic_suite_<timestamp>/ 아래에 기록한다.
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

from baseline_config import PROJECT_DIR, get_default_config
from observability import (
    configure_korean_font,
    encode_and_validate_target,
    save_json,
    split_feature_types,
)


def _find_latest_baseline_dir(experiments_root: Path) -> Path:
    """가장 최근에 성공한 logreg_baseline 실험 디렉터리를 찾는다."""
    candidates = sorted(
        [
            p
            for p in [*experiments_root.glob("*"), *experiments_root.glob("01_logreg_baseline/*")]
            if p.is_dir() and "logreg_baseline" in p.name and (p / "experiment_record.json").exists()
        ]
    )
    if not candidates:
        raise FileNotFoundError(f"Baseline 실험 디렉터리를 찾을 수 없습니다: {experiments_root}")
    return candidates[-1]


def _eval_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """공식 지표 ROC-AUC 및 보조 지표를 일관되게 계산한다."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "mean_prob": float(np.mean(y_prob)),
    }


def _cramers_v(series_cat: pd.Series, y: np.ndarray) -> float:
    """범주형 변수와 이진 타깃 간 Cramér's V를 계산한다."""
    ct = pd.crosstab(series_cat, y)
    obs = ct.to_numpy(dtype=np.float64)
    n = obs.sum()
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    expected = row_sums @ col_sums / n
    chi2 = float(np.sum((obs - expected) ** 2 / np.maximum(expected, 1e-12)))
    min_dim = min(obs.shape) - 1
    if min_dim <= 0 or n <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * min_dim)))


def _capture_fit_predict(
    name: str,
    fit_fn: Any,
    predict_fn: Any,
) -> Tuple[np.ndarray, float, float, List[str]]:
    """경고를 숨기지 않고 학습·예측을 수행한다."""
    warn_msgs: List[str] = []
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w_fit:
        warnings.simplefilter("always")
        model = fit_fn()
    fit_sec = time.perf_counter() - t0
    for w in w_fit:
        warn_msgs.append(f"[fit] {w.category.__name__}: {w.message}")

    t1 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w_pred:
        warnings.simplefilter("always")
        y_prob = predict_fn(model)
    pred_sec = time.perf_counter() - t1
    for w in w_pred:
        warn_msgs.append(f"[pred] {w.category.__name__}: {w.message}")

    return model, y_prob, fit_sec, pred_sec, warn_msgs


def run_suite() -> None:
    cfg = get_default_config()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = cfg.output.experiments_root / f"diagnostic_suite_{ts}"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    font_name = configure_korean_font(cfg.evaluation.preferred_korean_fonts)

    baseline_dir = _find_latest_baseline_dir(cfg.output.experiments_root)
    print("=" * 76)
    print(f"진단 실험 스위트 (실험 0~4) 시작 | 출력: {out_dir}")
    print(f"기준 Baseline 디렉터리: {baseline_dir.name}")
    print("=" * 76)

    # 공통 데이터 로드 및 분할
    df = pd.read_csv(cfg.data.train_path)
    numeric_cols, categorical_cols, bool_cols = split_feature_types(
        df,
        cfg.data.id_col,
        cfg.data.target_col,
        treat_bool_as_categorical=cfg.preprocessing.treat_bool_as_categorical,
    )
    y_all, _ = encode_and_validate_target(df[cfg.data.target_col], cfg.data.target_mapping)
    ids_all = df[cfg.data.id_col].to_numpy(dtype=np.int64, copy=True)
    raw_target_all = df[cfg.data.target_col].to_numpy(copy=True)
    feature_cols = numeric_cols + categorical_cols

    X_train, X_val, y_train, y_val, id_train, id_val, raw_y_train, raw_y_val = train_test_split(
        df[feature_cols],
        y_all,
        ids_all,
        raw_target_all,
        test_size=cfg.split.val_size,
        random_state=cfg.split.random_state,
        stratify=y_all,
    )
    del df, raw_target_all, raw_y_train

    # ======================================================================
    # 실험 0: C — 파이프라인 결함 여부 독립 점검
    # ======================================================================
    print("\n[실험 0] C — Baseline 파이프라인 무결성 점검")
    base_record = json.loads((baseline_dir / "experiment_record.json").read_text(encoding="utf-8"))
    base_pred_df = pd.read_csv(baseline_dir / "validation_predictions.csv")
    base_pipe = joblib.load(baseline_dir / "model_pipeline.joblib")
    base_scaler = base_pipe.named_steps["preprocessor"].named_transformers_["numeric"]
    base_clf = base_pipe.named_steps["classifier"]

    # 1. 정답 레이블 점검
    id_order_match = bool(np.array_equal(base_pred_df["id"].to_numpy(dtype=np.int64), id_val))
    label_raw_match = bool(np.array_equal(base_pred_df["y_true_label"].to_numpy(), raw_y_val))
    label_int_match = bool(np.array_equal(base_pred_df["y_true"].to_numpy(dtype=np.int64), y_val))
    mapping_ok = bool(
        ((base_pred_df["y_true_label"] == "No") == (base_pred_df["y_true"] == 0)).all()
        and ((base_pred_df["y_true_label"] == "Yes") == (base_pred_df["y_true"] == 1)).all()
    )

    # 2. 예측 확률 점검
    recomputed_prob = base_pipe.predict_proba(X_val)[:, 1]
    base_saved_prob = base_pred_df["y_prob"].to_numpy(dtype=np.float64)
    prob_exact_match = bool(np.allclose(recomputed_prob, base_saved_prob, atol=1e-12, rtol=0.0))
    classes_order = base_clf.classes_.tolist()
    mean_prob_yes = float(base_saved_prob[y_val == 1].mean())
    mean_prob_no = float(base_saved_prob[y_val == 0].mean())

    # 3. 데이터 분할 점검
    overlap_ids = int(len(np.intersect1d(id_train, id_val)))
    train_pos_rate = float(y_train.mean())
    val_pos_rate = float(y_val.mean())
    total_pos_rate = float(y_all.mean())

    # 4. 전처리 누수 점검 (scaler.mean_ / scale_이 Train 전용인지 검증)
    train_num_mean = X_train[numeric_cols].to_numpy(dtype=np.float64).mean(axis=0)
    train_num_std = X_train[numeric_cols].to_numpy(dtype=np.float64).std(axis=0)
    val_num_mean = X_val[numeric_cols].to_numpy(dtype=np.float64).mean(axis=0)
    scaler_mean_diff_train = float(np.max(np.abs(base_scaler.mean_ - train_num_mean)))
    scaler_std_diff_train = float(np.max(np.abs(base_scaler.scale_ - train_num_std)))
    scaler_mean_diff_val = float(np.max(np.abs(base_scaler.mean_ - val_num_mean)))
    val_scaled_means = base_scaler.transform(X_val[numeric_cols]).mean(axis=0)
    val_scaled_max_abs_mean = float(np.max(np.abs(val_scaled_means)))

    # 5. 평가 계산 독립 검증
    base_metrics = _eval_binary(y_val, base_saved_prob, threshold=0.5)
    recorded_auc = float(base_record["metrics"]["roc_auc"])
    auc_diff = abs(base_metrics["roc_auc"] - recorded_auc)
    flipped_auc = float(roc_auc_score(y_val, 1.0 - base_saved_prob))
    cm_rec = base_record["metrics"]["confusion_matrix"]
    cm_match = (
        base_metrics["tn"] == cm_rec["tn"]
        and base_metrics["fp"] == cm_rec["fp"]
        and base_metrics["fn"] == cm_rec["fn"]
        and base_metrics["tp"] == cm_rec["tp"]
    )

    exp0_checks = {
        "target_label_check": {
            "passed": id_order_match and label_raw_match and label_int_match and mapping_ok,
            "id_order_match": id_order_match,
            "raw_label_match": label_raw_match,
            "int_label_match": label_int_match,
            "no_is_0_yes_is_1_verified": mapping_ok,
        },
        "probability_direction_check": {
            "passed": (classes_order == [0, 1]) and prob_exact_match and (mean_prob_yes > mean_prob_no),
            "model_classes": classes_order,
            "saved_vs_recomputed_allclose": prob_exact_match,
            "mean_prob_actual_yes": round(mean_prob_yes, 6),
            "mean_prob_actual_no": round(mean_prob_no, 6),
            "flipped_1_minus_p_auc": round(flipped_auc, 6),
        },
        "split_integrity_check": {
            "passed": (overlap_ids == 0) and id_order_match and (abs(train_pos_rate - val_pos_rate) < 1e-4),
            "train_rows": int(len(y_train)),
            "val_rows": int(len(y_val)),
            "id_overlap_count": overlap_ids,
            "total_pos_rate": round(total_pos_rate, 6),
            "train_pos_rate": round(train_pos_rate, 6),
            "val_pos_rate": round(val_pos_rate, 6),
        },
        "preprocessing_leakage_check": {
            "passed": (scaler_mean_diff_train < 1e-9) and (scaler_std_diff_train < 1e-9) and (scaler_mean_diff_val > 1e-3),
            "max_abs_diff_scaler_mean_vs_train": scaler_mean_diff_train,
            "max_abs_diff_scaler_std_vs_train": scaler_std_diff_train,
            "max_abs_diff_scaler_mean_vs_val": scaler_mean_diff_val,
            "val_scaled_max_abs_mean": val_scaled_max_abs_mean,
        },
        "metric_recalculation_check": {
            "passed": (auc_diff < 1e-12) and cm_match,
            "recomputed_roc_auc": base_metrics["roc_auc"],
            "recorded_roc_auc": recorded_auc,
            "abs_auc_diff": auc_diff,
            "confusion_matrix_match": cm_match,
            "recomputed_cm": {k: base_metrics[k] for k in ("tn", "fp", "fn", "tp")},
        },
    }
    all_exp0_passed = all(v["passed"] for v in exp0_checks.values())
    print(f"  • 전체 5개 점검 통과 여부: {all_exp0_passed}")
    for k, v in exp0_checks.items():
        print(f"    - {k}: {'PASS' if v['passed'] else 'FAIL'}")

    # Baseline 재사용을 위한 전처리 행렬 1회 생성 (실험 1 공용)
    prep_base = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_cols),
            ("categorical", OneHotEncoder(drop="first", handle_unknown="error", sparse_output=True), categorical_cols),
        ],
        remainder="drop",
    )
    X_train_base = prep_base.fit_transform(X_train)
    X_val_base = prep_base.transform(X_val)

    experiments_table: List[Dict[str, Any]] = []
    roc_curves_store: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    def _add_row(
        exp_id: str,
        group: str,
        change_desc: str,
        metrics: Dict[str, Any],
        fit_sec: float,
        n_iter: Any,
        warnings_list: List[str],
        note: str,
        y_prob_arr: np.ndarray | None = None,
    ) -> None:
        row = {
            "experiment_id": exp_id,
            "group": group,
            "change": change_desc,
            "roc_auc": metrics["roc_auc"],
            "delta_roc_auc_vs_base": metrics["roc_auc"] - base_metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "log_loss": metrics["log_loss"],
            "brier_score": metrics["brier_score"],
            "threshold": metrics["threshold"],
            "recall": metrics["recall"],
            "precision": metrics["precision"],
            "f1": metrics["f1"],
            "accuracy": metrics["accuracy"],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
            "fit_sec": round(fit_sec, 3),
            "n_iter": n_iter,
            "warning_count": len(warnings_list),
            "warnings": warnings_list,
            "note": note,
        }
        experiments_table.append(row)
        if y_prob_arr is not None:
            fpr, tpr, _ = roc_curve(y_val, y_prob_arr)
            roc_curves_store[exp_id] = (fpr, tpr, metrics["roc_auc"])
        print(
            f"  • {exp_id:10s} | AUC={metrics['roc_auc']:.6f} (Δ={row['delta_roc_auc_vs_base']:+.6f}) | "
            f"Recall={metrics['recall']:.4f} | Prec={metrics['precision']:.4f} | "
            f"F1={metrics['f1']:.4f} | LogLoss={metrics['log_loss']:.5f} | warn={len(warnings_list)}"
        )

    _add_row(
        "BASELINE",
        "기준",
        "LogReg(solver=lbfgs, C=1.0, max_iter=1000, class_weight=None, tol=1e-4), thr=0.50",
        base_metrics,
        float(base_record["timings"]["model_fit_sec"]),
        base_record["training_observability"]["n_iter"],
        [],
        "Mission 01 기준 모델",
        y_prob_arr=base_saved_prob,
    )

    # ======================================================================
    # 실험 1: B-2 — Logistic Regression 학습 설정 변경 (입력 62차원 고정)
    # ======================================================================
    print("\n[실험 1] B-2 — Logistic Regression 학습 설정 변경")
    lr_configs = [
        ("EXP-1A", "C=0.01 (강한 L2 정규화)", dict(solver="lbfgs", C=0.01, max_iter=1000, class_weight=None, tol=1e-4, random_state=42)),
        ("EXP-1B", "C=0.1 (중간 L2 정규화)", dict(solver="lbfgs", C=0.1, max_iter=1000, class_weight=None, tol=1e-4, random_state=42)),
        ("EXP-1C", "C=10.0 (약한 L2 정규화)", dict(solver="lbfgs", C=10.0, max_iter=1000, class_weight=None, tol=1e-4, random_state=42)),
        ("EXP-1D", "C=100.0 (매우 약한 L2 정규화)", dict(solver="lbfgs", C=100.0, max_iter=1000, class_weight=None, tol=1e-4, random_state=42)),
        ("EXP-1E", "tol=1e-6 (수렴 정밀도 강화)", dict(solver="lbfgs", C=1.0, max_iter=1000, class_weight=None, tol=1e-6, random_state=42)),
        ("EXP-1F", "class_weight='balanced' (클래스 불균형 가중치)", dict(solver="lbfgs", C=1.0, max_iter=1000, class_weight="balanced", tol=1e-4, random_state=42)),
    ]

    for exp_id, desc, params in lr_configs:
        clf_i, prob_i, fit_s, _, w_i = _capture_fit_predict(
            exp_id,
            lambda p=params: LogisticRegression(**p).fit(X_train_base, y_train),
            lambda m: m.predict_proba(X_val_base)[:, 1],
        )
        met_i = _eval_binary(y_val, prob_i, threshold=0.5)
        _add_row(exp_id, "실험1 (B-2)", desc, met_i, fit_s, clf_i.n_iter_.tolist(), w_i, "입력 62차원 고정")

    # 보조 분석: Baseline 동일 확률에서 임계값(threshold) 민감도 분석
    print("\n  [보조 분석] Baseline 동일 확률(ROC-AUC 불변)에서 분류 임계값 민감도")
    thresholds_grid = np.linspace(0.05, 0.95, 91)
    thr_curve_rows: List[Dict[str, float]] = []
    for thr in thresholds_grid:
        yp = (base_saved_prob >= thr).astype(np.int64)
        thr_curve_rows.append(
            {
                "threshold": round(float(thr), 4),
                "recall": float(recall_score(y_val, yp, zero_division=0)),
                "precision": float(precision_score(y_val, yp, zero_division=0)),
                "f1": float(f1_score(y_val, yp, zero_division=0)),
            }
        )
    best_f1_row = max(thr_curve_rows, key=lambda r: r["f1"])
    special_thresholds = [
        ("0.50 (기본값)", 0.50),
        ("0.30", 0.30),
        ("0.25", 0.25),
        (f"{val_pos_rate:.4f} (실제 이탈 비율)", val_pos_rate),
        (f"{best_f1_row['threshold']:.2f} (F1 최대)", best_f1_row["threshold"]),
    ]
    threshold_table: List[Dict[str, Any]] = []
    for label, thr in special_thresholds:
        m_thr = _eval_binary(y_val, base_saved_prob, threshold=thr)
        threshold_table.append({"label": label, **m_thr})
        print(
            f"    - thr={label:24s} | AUC={m_thr['roc_auc']:.6f} | "
            f"Recall={m_thr['recall']:.4f} | Prec={m_thr['precision']:.4f} | F1={m_thr['f1']:.4f} | "
            f"TP={m_thr['tp']:,} FN={m_thr['fn']:,} FP={m_thr['fp']:,}"
        )

    # ======================================================================
    # 실험 2: B-1 — 모델 표현력 확장 (비선형성 / 상호작용)
    # ======================================================================
    print("\n[실험 2] B-1 — 복잡한 관계(비선형·상호작용) 표현 확장")

    # EXP-2A: PolynomialFeatures(degree=2) on 20 numeric cols + OHE cat cols -> LogisticRegression
    num_poly_pipe = Pipeline(
        steps=[
            ("scale_before", StandardScaler()),
            ("poly2", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale_after", StandardScaler()),
        ]
    )
    prep_poly = ColumnTransformer(
        transformers=[
            ("numeric_poly2", num_poly_pipe, numeric_cols),
            ("categorical", OneHotEncoder(drop="first", handle_unknown="error", sparse_output=True), categorical_cols),
        ],
        remainder="drop",
    )
    t_pp = time.perf_counter()
    X_train_poly = prep_poly.fit_transform(X_train)
    X_val_poly = prep_poly.transform(X_val)
    poly_prep_sec = time.perf_counter() - t_pp
    poly_dim = int(X_train_poly.shape[1])

    clf_2a, prob_2a, fit_2a, _, w_2a = _capture_fit_predict(
        "EXP-2A",
        lambda: LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42).fit(X_train_poly, y_train),
        lambda m: m.predict_proba(X_val_poly)[:, 1],
    )
    met_2a = _eval_binary(y_val, prob_2a, threshold=0.5)
    _add_row(
        "EXP-2A",
        "실험2 (B-1)",
        f"Poly2(수치형 20→230개 2차·교호항) + OHE(42개) = {poly_dim}차원 + LogReg(C=1.0)",
        met_2a,
        fit_2a,
        clf_2a.n_iter_.tolist(),
        w_2a,
        f"전처리 소요 {poly_prep_sec:.2f}초",
        y_prob_arr=prob_2a,
    )
    del X_train_poly, X_val_poly, clf_2a

    # 트리 모델용 OrdinalEncoder (Train 전용 fit, 범주형 네이티브 처리)
    prep_ord = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_cols),
            (
                "categorical",
                OrdinalEncoder(handle_unknown="error", dtype=np.int32),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )
    X_train_ord = prep_ord.fit_transform(X_train)
    X_val_ord = prep_ord.transform(X_val)
    cat_indices = list(range(len(numeric_cols), len(numeric_cols) + len(categorical_cols)))

    # EXP-2B: HistGradientBoostingClassifier (sklearn 내장, Validation 누수 없음)
    clf_2b, prob_2b, fit_2b, _, w_2b = _capture_fit_predict(
        "EXP-2B",
        lambda: HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            categorical_features=cat_indices,
            early_stopping=False,
            random_state=42,
        ).fit(X_train_ord, y_train),
        lambda m: m.predict_proba(X_val_ord)[:, 1],
    )
    met_2b = _eval_binary(y_val, prob_2b, threshold=0.5)
    _add_row(
        "EXP-2B",
        "실험2 (B-1)",
        "HistGradientBoosting(max_iter=300, lr=0.05, max_leaf_nodes=31, cat native, early_stop=False)",
        met_2b,
        fit_2b,
        [int(clf_2b.n_iter_)],
        w_2b,
        "비선형 분할 + 고차 상호작용 (sklearn 내장)",
        y_prob_arr=prob_2b,
    )

    # EXP-2C: LightGBM (Validation 누수 없음, 고정 설정)
    X_train_lgb = X_train.copy()
    X_val_lgb = X_val.copy()
    for c in categorical_cols:
        cats = pd.Categorical(X_train_lgb[c]).categories
        X_train_lgb[c] = pd.Categorical(X_train_lgb[c], categories=cats)
        X_val_lgb[c] = pd.Categorical(X_val_lgb[c], categories=cats)

    clf_2c, prob_2c, fit_2c, _, w_2c = _capture_fit_predict(
        "EXP-2C",
        lambda: lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ).fit(X_train_lgb, y_train, categorical_feature=categorical_cols),
        lambda m: m.predict_proba(X_val_lgb)[:, 1],
    )
    met_2c = _eval_binary(y_val, prob_2c, threshold=0.5)
    _add_row(
        "EXP-2C",
        "실험2 (B-1)",
        "LightGBM(n_estimators=500, lr=0.05, num_leaves=31, cat native, no early stopping)",
        met_2c,
        fit_2c,
        [500],
        w_2c,
        "비선형 GBDT 벤치마크 (Validation 누수 없음)",
        y_prob_arr=prob_2c,
    )

    # 최고 성능 모델 선정 (공식 지표 ROC-AUC 기준)
    model_candidates = [
        ("BASELINE", base_saved_prob, base_metrics),
        ("EXP-2A", prob_2a, met_2a),
        ("EXP-2B", prob_2b, met_2b),
        ("EXP-2C", prob_2c, met_2c),
    ]
    best_id, best_prob, best_metrics = max(model_candidates, key=lambda x: x[2]["roc_auc"])
    best_model_is_lgb = best_id == "EXP-2C"

    # EXP-3 정량 비교 요약
    exp3_summary = {
        "baseline_roc_auc": base_metrics["roc_auc"],
        "poly2_roc_auc": met_2a["roc_auc"],
        "histgb_roc_auc": met_2b["roc_auc"],
        "lightgbm_roc_auc": met_2c["roc_auc"],
        "delta_poly2_vs_baseline": met_2a["roc_auc"] - base_metrics["roc_auc"],
        "delta_histgb_vs_baseline": met_2b["roc_auc"] - base_metrics["roc_auc"],
        "delta_lgb_vs_baseline": met_2c["roc_auc"] - base_metrics["roc_auc"],
        "delta_histgb_vs_poly2": met_2b["roc_auc"] - met_2a["roc_auc"],
        "delta_lgb_vs_poly2": met_2c["roc_auc"] - met_2a["roc_auc"],
        "best_model_id": best_id,
        "best_model_roc_auc": best_metrics["roc_auc"],
        "best_model_delta_vs_baseline": best_metrics["roc_auc"] - base_metrics["roc_auc"],
        "best_model_at_prior_rate_threshold": _eval_binary(y_val, best_prob, threshold=val_pos_rate),
    }
    print("\n[실험 3] B-3 — 복잡한 관계의 성능 기여 정량 비교")
    print(f"  • Poly2 - Baseline  : Δ ROC-AUC = {exp3_summary['delta_poly2_vs_baseline']:+.6f}")
    print(f"  • HistGB - Baseline : Δ ROC-AUC = {exp3_summary['delta_histgb_vs_baseline']:+.6f}")
    print(f"  • LightGBM - Baseline: Δ ROC-AUC = {exp3_summary['delta_lgb_vs_baseline']:+.6f}")
    print(f"  • LightGBM - Poly2  : Δ ROC-AUC = {exp3_summary['delta_lgb_vs_poly2']:+.6f}")

    # ======================================================================
    # 실험 4: A — 입력 정보 부족 여부 진단
    # ======================================================================
    print("\n[실험 4] A — 입력 정보량 및 신호 강도 진단")

    # 4-1. 단변량 예측력 분석 (Validation 기준이 아닌 Train 기준 측정하여 순수 신호 확인)
    univariate_rows: List[Dict[str, Any]] = []
    for col in numeric_cols:
        vals = X_train[col].to_numpy(dtype=np.float64)
        auc_raw = float(roc_auc_score(y_train, vals))
        auc_strength = max(auc_raw, 1.0 - auc_raw)
        corr = float(np.corrcoef(vals, y_train)[0, 1])
        univariate_rows.append(
            {
                "column": col,
                "type": "numeric",
                "metric_name": "단변량 ROC-AUC 강도",
                "strength": auc_strength,
                "signed_detail": f"AUC={auc_raw:.4f}, r={corr:+.4f}",
            }
        )
    for col in categorical_cols:
        cv = _cramers_v(X_train[col], y_train)
        grp_rates = pd.Series(y_train).groupby(X_train[col].to_numpy(), observed=False).mean()
        rate_span = float(grp_rates.max() - grp_rates.min())
        univariate_rows.append(
            {
                "column": col,
                "type": "bool" if col in bool_cols else "categorical",
                "metric_name": "Cramér's V / 이탈률 격차",
                "strength": cv,
                "signed_detail": f"V={cv:.4f}, 격차={rate_span*100:.2f}%p",
            }
        )
    uni_df = pd.DataFrame(univariate_rows).sort_values("strength", ascending=False).reset_index(drop=True)
    uni_df.to_csv(out_dir / "exp4_univariate_signal.csv", index=False, encoding="utf-8-sig")

    # 4-2. Permutation Importance (Validation 기준, 최고 트리 모델)
    print(f"  • Permutation Importance 계산 중 ({best_id if best_id in ('EXP-2B', 'EXP-2C') else 'EXP-2B'}, n_repeats=3)...")
    t_pi = time.perf_counter()
    if best_model_is_lgb:
        pi_res = permutation_importance(
            clf_2c,
            X_val_lgb,
            y_val,
            scoring="roc_auc",
            n_repeats=3,
            random_state=42,
            n_jobs=1,
        )
        pi_cols = list(X_val_lgb.columns)
        pi_model_used = "EXP-2C (LightGBM)"
    else:
        pi_res = permutation_importance(
            clf_2b,
            X_val_ord,
            y_val,
            scoring="roc_auc",
            n_repeats=3,
            random_state=42,
            n_jobs=1,
        )
        pi_cols = numeric_cols + categorical_cols
        pi_model_used = "EXP-2B (HistGradientBoosting)"

    pi_df = pd.DataFrame(
        {
            "column": pi_cols,
            "type": ["numeric" if c in numeric_cols else ("bool" if c in bool_cols else "categorical") for c in pi_cols],
            "importance_mean_auc_drop": pi_res.importances_mean,
            "importance_std": pi_res.importances_std,
        }
    ).sort_values("importance_mean_auc_drop", ascending=False).reset_index(drop=True)
    pi_df.to_csv(out_dir / "exp4_permutation_importance.csv", index=False, encoding="utf-8-sig")
    print(f"    완료 ({time.perf_counter() - t_pi:.2f}초)")

    # 4-3. 피처 그룹 Ablation (수치형만 / 범주형만 / 전체) — Baseline과 동일 LogReg
    X_tr_num = StandardScaler().fit_transform(X_train[numeric_cols])
    sc_num_only = StandardScaler().fit(X_train[numeric_cols])
    X_tr_num_only = sc_num_only.transform(X_train[numeric_cols])
    X_va_num_only = sc_num_only.transform(X_val[numeric_cols])
    del X_tr_num

    ohe_cat_only = OneHotEncoder(drop="first", handle_unknown="error", sparse_output=True).fit(X_train[categorical_cols])
    X_tr_cat_only = ohe_cat_only.transform(X_train[categorical_cols])
    X_va_cat_only = ohe_cat_only.transform(X_val[categorical_cols])

    _, prob_num_only, fit_num, _, _ = _capture_fit_predict(
        "EXP-4-NUM",
        lambda: LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42).fit(X_tr_num_only, y_train),
        lambda m: m.predict_proba(X_va_num_only)[:, 1],
    )
    _, prob_cat_only, fit_cat, _, _ = _capture_fit_predict(
        "EXP-4-CAT",
        lambda: LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42).fit(X_tr_cat_only, y_train),
        lambda m: m.predict_proba(X_va_cat_only)[:, 1],
    )
    ablation_summary = {
        "numeric_only_20": _eval_binary(y_val, prob_num_only, threshold=0.5),
        "categorical_only_7": _eval_binary(y_val, prob_cat_only, threshold=0.5),
        "all_features_27": base_metrics,
    }
    print(f"  • Ablation ROC-AUC — 수치형 20개만: {ablation_summary['numeric_only_20']['roc_auc']:.6f} | "
          f"범주형 7개만: {ablation_summary['categorical_only_7']['roc_auc']:.6f} | "
          f"전체 27개: {base_metrics['roc_auc']:.6f}")

    # 4-4. 불확실 구간 및 오분류 분포 관측 (최고 모델 vs Baseline)
    def _uncertainty_profile(y_t: np.ndarray, y_p: np.ndarray) -> Dict[str, Any]:
        return {
            "mid_020_060_ratio": float(((y_p >= 0.20) & (y_p <= 0.60)).mean()),
            "mid_040_060_ratio": float(((y_p >= 0.40) & (y_p <= 0.60)).mean()),
            "actual_yes_but_prob_lt_010_ratio": float((y_p[y_t == 1] < 0.10).mean()),
            "actual_yes_but_prob_lt_020_ratio": float((y_p[y_t == 1] < 0.20).mean()),
            "actual_no_but_prob_gt_050_ratio": float((y_p[y_t == 0] > 0.50).mean()),
            "actual_no_but_prob_gt_070_ratio": float((y_p[y_t == 0] > 0.70).mean()),
            "prob_q10_q50_q90": [float(np.quantile(y_p, q)) for q in (0.10, 0.50, 0.90)],
        }

    exp4_uncertainty = {
        "baseline": _uncertainty_profile(y_val, base_saved_prob),
        "best_model": {"model_id": best_id, **_uncertainty_profile(y_val, best_prob)},
    }

    # ======================================================================
    # 시각화 5종 생성 (한국어)
    # ======================================================================
    print("\n[시각화] 한국어 진단 그래프 5종 생성")

    # 1. 실험별 ROC-AUC 비교 막대그래프
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ids = [r["experiment_id"] for r in experiments_table]
    aucs = [r["roc_auc"] for r in experiments_table]
    bar_colors = []
    for r in experiments_table:
        if r["experiment_id"] == "BASELINE":
            bar_colors.append("#457b9d")
        elif "실험1" in r["group"]:
            bar_colors.append("#2a9d8f")
        else:
            bar_colors.append("#e76f51")
    bars = ax.bar(ids, aucs, color=bar_colors, edgecolor="white", width=0.65)
    ax.axhline(base_metrics["roc_auc"], color="#264653", linestyle="--", lw=1.3, label=f"Baseline ({base_metrics['roc_auc']:.5f})")
    y_min = max(0.5, min(aucs) - 0.01)
    y_max = max(aucs) + 0.012
    ax.set_ylim(y_min, y_max)
    for b, v in zip(bars, aucs):
        ax.text(b.get_x() + b.get_width() / 2, v + (y_max - y_min) * 0.018, f"{v:.5f}", ha="center", va="bottom", fontsize=8.3, rotation=20)
    ax.set_title("실험별 Validation ROC-AUC 비교 (실험 1: 학습 설정 / 실험 2: 모델 표현력)", fontsize=12.5, pad=12)
    ax.set_xlabel("실험 ID", fontsize=10.5)
    ax.set_ylabel("Validation ROC-AUC", fontsize=10.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "01_experiment_roc_auc_comparison.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    # 2. Baseline 임계값(Threshold) 트레이드오프
    thrs = [r["threshold"] for r in thr_curve_rows]
    recs = [r["recall"] for r in thr_curve_rows]
    precs = [r["precision"] for r in thr_curve_rows]
    f1s = [r["f1"] for r in thr_curve_rows]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(thrs, recs, color="#e76f51", lw=2.2, label="Recall (실제 이탈자 탐지율)")
    ax.plot(thrs, precs, color="#2a9d8f", lw=2.2, label="Precision (이탈 판정 정밀도)")
    ax.plot(thrs, f1s, color="#264653", lw=2.2, label="F1-score")
    ax.axvline(0.50, color="#6c757d", linestyle="--", lw=1.4, label="기본 임계값 (0.50)")
    ax.axvline(val_pos_rate, color="#f4a261", linestyle=":", lw=1.8, label=f"실제 이탈 비율 ({val_pos_rate:.4f})")
    ax.axvline(best_f1_row["threshold"], color="#1d3557", linestyle="-.", lw=1.4, label=f"F1 최대 임계값 ({best_f1_row['threshold']:.2f})")
    ax.set_title("Baseline 동일 예측 확률에서의 분류 임계값별 지표 변화 (ROC-AUC는 0.83135로 동일)", fontsize=12, pad=12)
    ax.set_xlabel("분류 임계값 (Threshold)", fontsize=10.5)
    ax.set_ylabel("지표 값", fontsize=10.5)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=9.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_threshold_tradeoff_baseline.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    # 3. Permutation Importance (상위 전체 27개 원본 변수)
    pi_plot = pi_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    pcolors = ["#457b9d" if t == "numeric" else "#e9c46a" for t in pi_plot["type"]]
    ax.barh(pi_plot["column"], pi_plot["importance_mean_auc_drop"], xerr=pi_plot["importance_std"], color=pcolors, ecolor="#333333", capsize=2)
    ax.axvline(0.0, color="#222222", lw=0.9)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor="#457b9d", label="수치형 변수"),
            Patch(facecolor="#e9c46a", label="범주형 / 불리언 변수"),
        ],
        loc="lower right",
        fontsize=9.5,
    )
    ax.set_title(f"실험 4 — Permutation Importance (Validation ROC-AUC 하락폭, {pi_model_used})", fontsize=12, pad=12)
    ax.set_xlabel("변수 셔플 시 ROC-AUC 하락폭 (평균 ± 표준편차, n_repeats=3)", fontsize=10)
    ax.set_ylabel("원본 변수", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "03_permutation_importance.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    # 4. ROC 곡선 비교 (Baseline vs Poly2 vs HistGB vs LightGBM)
    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    curve_styles = {
        "BASELINE": ("Baseline LogReg", "#457b9d", "-"),
        "EXP-2A": ("Poly2 LogReg", "#2a9d8f", "--"),
        "EXP-2B": ("HistGradientBoosting", "#f4a261", "-."),
        "EXP-2C": ("LightGBM", "#e76f51", ":"),
    }
    for key, (label, col_hex, ls) in curve_styles.items():
        if key in roc_curves_store:
            fpr, tpr, auc_v = roc_curves_store[key]
            ax.plot(fpr, tpr, color=col_hex, linestyle=ls, lw=2.0, label=f"{label} (AUC = {auc_v:.5f})")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", lw=1.0, label="무작위 기준선 (0.50000)")
    ax.set_title("모델 표현력별 ROC 곡선 비교 (Validation 세트)", fontsize=12.5, pad=12)
    ax.set_xlabel("위양성률 (FPR)", fontsize=10.5)
    ax.set_ylabel("진양성률 (TPR / Recall)", fontsize=10.5)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "04_roc_curve_comparison.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    # 5. Calibration 곡선 비교 (Baseline vs 최고 모델)
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    prob_true_b, prob_pred_b = calibration_curve(y_val, base_saved_prob, n_bins=10, strategy="quantile")
    prob_true_best, prob_pred_best = calibration_curve(y_val, best_prob, n_bins=10, strategy="quantile")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", lw=1.2, label="완벽 보정선 (y = x)")
    ax.plot(prob_pred_b, prob_true_b, "o-", color="#457b9d", lw=2.0, label=f"Baseline LogReg (Brier={base_metrics['brier_score']:.5f})")
    ax.plot(prob_pred_best, prob_true_best, "s-", color="#e76f51", lw=2.0, label=f"{best_id} (Brier={best_metrics['brier_score']:.5f})")
    ax.set_title("예측 확률 보정 곡선 (Calibration Curve, 분위수 10구간)", fontsize=12.2, pad=12)
    ax.set_xlabel("구간 평균 예측 확률", fontsize=10.5)
    ax.set_ylabel("구간 실제 이탈 비율", fontsize=10.5)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "05_calibration_curve_comparison.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    # 결과 저장
    pd.DataFrame(experiments_table).to_csv(out_dir / "experiments_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(threshold_table).to_csv(out_dir / "threshold_sensitivity_baseline.csv", index=False, encoding="utf-8-sig")

    full_results = {
        "suite_dir": str(out_dir),
        "baseline_source_dir": str(baseline_dir),
        "selected_korean_font": font_name,
        "exp0_integrity_checks": {"all_passed": all_exp0_passed, "checks": exp0_checks},
        "experiments_table": experiments_table,
        "threshold_sensitivity_baseline": threshold_table,
        "exp3_complexity_summary": exp3_summary,
        "exp4_ablation": ablation_summary,
        "exp4_uncertainty": exp4_uncertainty,
        "exp4_pi_model_used": pi_model_used,
        "exp4_top10_permutation_importance": pi_df.head(10).to_dict(orient="records"),
        "exp4_bottom10_permutation_importance": pi_df.tail(10).to_dict(orient="records"),
        "exp4_top10_univariate": uni_df.head(10).to_dict(orient="records"),
    }
    save_json(full_results, out_dir / "diagnostic_results.json")

    print("\n" + "=" * 76)
    print(f"진단 실험 스위트 완료! 결과 저장 위치: {out_dir}")
    print("=" * 76)


if __name__ == "__main__":
    run_suite()
