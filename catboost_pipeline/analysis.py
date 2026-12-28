"""학습 완료 후 분석 지표 (Feature Importance, 예측 분포).

이 지표들은 매 반복 계산하지 않는다. 모든 Fold 학습이 끝난 뒤 한 번만 계산해 로그와 CSV로 남긴다.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .live_logger import dpad


def aggregate_feature_importance(per_fold: List[Dict[str, float]]) -> pd.DataFrame:
    """Fold별 PredictionValuesChange 중요도를 평균·표준편차로 묶는다 (합계 100 기준)."""
    df = pd.DataFrame(per_fold)
    out = pd.DataFrame({
        "feature": df.columns,
        "importance_mean": df.mean(axis=0).values,
        "importance_std": df.std(axis=0, ddof=0).values,
    })
    for i in range(len(df)):
        out[f"fold{i + 1}"] = df.iloc[i].values
    out = out.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def render_feature_importance(fi: pd.DataFrame, top_n: int, bar_width: int = 40) -> List[str]:
    top = fi.head(top_n)
    max_val = float(top["importance_mean"].max()) or 1.0
    lines = [f"{'Rank':>4}  {'Feature':<30} {'Mean %':>7} {'± Std':>7}  " + "막대 (최댓값 기준)"]
    for _, r in top.iterrows():
        bar = "#" * max(1, int(round(r["importance_mean"] / max_val * bar_width)))
        lines.append(
            f"{int(r['rank']):>4}  {r['feature']:<30} {r['importance_mean']:7.2f} {r['importance_std']:7.2f}  {bar}"
        )
    return lines


def prediction_distribution(
    oof: np.ndarray, y: np.ndarray, test_pred: np.ndarray, n_bins: int
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, float]]]:
    """예측 확률 분포를 구간별 개수·비율로 정리한다.

    반환: (구간 분포 표, OOF 예측 10분위 보정표, 요약 통계)
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    labels = [f"[{edges[i]:.1f}, {edges[i + 1]:.1f}{']' if i == n_bins - 1 else ')'}" for i in range(n_bins)]
    oof_bin = np.clip(np.digitize(oof, edges[1:-1]), 0, n_bins - 1)
    test_bin = np.clip(np.digitize(test_pred, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = oof_bin == b
        rows.append({
            "bin": labels[b],
            "oof_count": int(mask.sum()),
            "oof_share": float(mask.mean()),
            "oof_actual_positive_rate": float(y[mask].mean()) if mask.any() else np.nan,
            "test_count": int((test_bin == b).sum()),
            "test_share": float((test_bin == b).mean()),
        })
    dist = pd.DataFrame(rows)

    # OOF 예측 10분위별 평균 예측 vs 실제 양성 비율 (확률이 실제 비율과 맞는지 확인)
    dec = pd.qcut(pd.Series(oof).rank(method="first"), 10, labels=False)
    calib = (
        pd.DataFrame({"decile": dec + 1, "pred": oof, "y": y})
        .groupby("decile")
        .agg(count=("y", "size"), mean_pred=("pred", "mean"), actual_rate=("y", "mean"),
             min_pred=("pred", "min"), max_pred=("pred", "max"))
        .reset_index()
    )

    def _summary(a: np.ndarray) -> Dict[str, float]:
        q = np.quantile(a, [0.01, 0.25, 0.5, 0.75, 0.99])
        return {
            "mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()),
            "q01": float(q[0]), "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]),
            "q99": float(q[4]), "max": float(a.max()), "share_ge_0_5": float((a >= 0.5).mean()),
        }

    summary = {"oof": _summary(oof), "test": _summary(test_pred), "train_positive_rate": float(y.mean())}
    return dist, calib, summary


def render_distribution(dist: pd.DataFrame, calib: pd.DataFrame, summary: Dict, n_folds: int) -> List[str]:
    lines = [f"예측 확률 구간 분포 (OOF = 각 행이 검증 Fold일 때의 예측, Test = {n_folds}개 Fold 모델 평균 예측)"]
    lines.append(" ".join([
        dpad("구간", 12), dpad("OOF 개수", 10, ">"), dpad("OOF 비율", 9, ">"), dpad("OOF 실제 양성률", 15, ">"),
        dpad("Test 개수", 10, ">"), dpad("Test 비율", 9, ">"),
    ]) + "  Test 막대")
    for _, r in dist.iterrows():
        bar = "#" * int(round(r["test_share"] * 60))
        rate = "-" if pd.isna(r["oof_actual_positive_rate"]) else f"{r['oof_actual_positive_rate']:.4f}"
        lines.append(
            f"{r['bin']:<12} {r['oof_count']:>10,} {r['oof_share']*100:8.2f}% {rate:>15} "
            f"{r['test_count']:>10,} {r['test_share']*100:8.2f}%  {bar}"
        )
    lines.append("")
    for name in ("oof", "test"):
        s = summary[name]
        lines.append(
            f"{name.upper():<4} 요약: mean={s['mean']:.4f} std={s['std']:.4f} min={s['min']:.4f} "
            f"q01={s['q01']:.4f} median={s['median']:.4f} q99={s['q99']:.4f} max={s['max']:.4f} "
            f">=0.5 비율={s['share_ge_0_5']*100:.2f}%"
        )
    lines.append(f"Train 실제 양성 비율 = {summary['train_positive_rate']:.4f}")
    lines.append("")
    lines.append("OOF 예측 10분위 보정표 (평균 예측과 실제 양성률이 가까울수록 확률이 잘 맞음)")
    lines.append(" ".join([
        dpad("분위", 4, ">"), dpad("개수", 9, ">"), dpad("평균 예측", 10, ">"), dpad("실제 양성률", 11, ">"),
        dpad("최소 예측", 10, ">"), dpad("최대 예측", 10, ">"),
    ]))
    for _, r in calib.iterrows():
        lines.append(
            f"{int(r['decile']):>4} {int(r['count']):>9,} {r['mean_pred']:10.4f} {r['actual_rate']:11.4f} "
            f"{r['min_pred']:10.4f} {r['max_pred']:10.4f}"
        )
    return lines
