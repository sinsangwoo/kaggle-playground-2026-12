"""제출 파일 작성과 검증."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from .config import DataConfig


def write_submission(test_ids: np.ndarray, test_pred: np.ndarray, sample: pd.DataFrame,
                     cfg: DataConfig, path: Path) -> pd.DataFrame:
    """sample_submission의 ID 순서대로 확률을 정렬해 저장한다."""
    id_col, pred_col = cfg.submission_columns
    pred = pd.Series(test_pred, index=test_ids).reindex(sample[id_col].values)
    sub = pd.DataFrame({id_col: sample[id_col].values, pred_col: pred.values})
    sub.to_csv(path, index=False)
    return sub


def verify_submission(path: Path, sample: pd.DataFrame, cfg: DataConfig) -> Dict[str, Any]:
    """디스크에 저장된 파일을 다시 읽어 형식을 검증한다."""
    id_col, pred_col = cfg.submission_columns
    sub = pd.read_csv(path)
    pred = pd.to_numeric(sub.get(pred_col, pd.Series(dtype=float)), errors="coerce")
    checks = {
        "columns_exact": list(sub.columns) == list(cfg.submission_columns),
        "row_count_matches_sample": len(sub) == len(sample),
        "id_no_missing": bool(sub[id_col].notna().all()),
        "id_no_duplicates": bool(not sub[id_col].duplicated().any()),
        "id_order_matches_sample": len(sub) == len(sample) and bool(np.array_equal(sub[id_col].values, sample[id_col].values)),
        "pred_no_missing": bool(pred.notna().all()) and len(pred) > 0,
        "pred_finite": bool(np.isfinite(pred.to_numpy(dtype=float)).all()),
        "pred_in_0_1": bool(((pred >= 0) & (pred <= 1)).all()),
        "pred_not_constant": int(pred.nunique()) > 1,
        "pred_not_binary": not set(pred.dropna().unique()).issubset({0.0, 1.0}),
    }
    return {
        "all_passed": bool(all(checks.values())),
        "checks": checks,
        "file_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "shape": list(sub.shape),
        "pred_mean": float(pred.mean()),
        "pred_min": float(pred.min()),
        "pred_max": float(pred.max()),
        "head_3": sub.head(3).to_dict(orient="records"),
    }
