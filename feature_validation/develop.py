"""1차 평가표에서 90점에 못 미친 뒤의 후보 발전: C1·C2만 먼저 잰다 (PROTOCOL.md의 추가 후보 절).

사용: python feature_validation/develop.py
결과는 experiments/06_feature_discovery/analysis/variants.json에 항목이 끝날 때마다 저장한다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analyze  # noqa: E402
import score  # noqa: E402

DIVISORS = [500, 250, 200, 2000]
PATH = score.ANALYSIS / "variants.json"


def main() -> None:
    train, X, y, categorical = score.load_frame()
    base = pd.read_csv(analyze.DEFAULT_BASELINE / "oof_predictions.csv")
    assert np.array_equal(base["id"].to_numpy(), train["id"].to_numpy())
    p = base["pred"].clip(1e-7, 1 - 1e-7).to_numpy()
    logit, fold = np.log(p / (1 - p)), base["fold"].to_numpy()
    orig = json.loads((score.ANALYSIS / "c1c2.json").read_text(encoding="utf-8"))["residual"]["_orig27"]

    rows = json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else [
        {"name": f"income_mod{d}", "divisor": d, "r2": None, "C1": None, "residual_delta": None, "C2": None,
         "max_total": None, "state": "대기"} for d in DIVISORS]

    def save() -> None:
        PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    X_lgb = X.copy()
    for c in categorical:
        X_lgb[c] = X_lgb[c].astype("category")

    for row in rows:
        values = train["monthly_income"] % row["divisor"]
        if row["r2"] is None:
            row["state"] = "새 정보 측정 중"
            save()
            row["r2"] = score.reconstruction_r2(X, categorical, values.astype(float).to_numpy())
            row["C1"] = score.c1_points(row["r2"])
            print(f"C1 {row['name']}: R2={row['r2']:.4f} ({row['C1']}점)", flush=True)
        if row["C2"] is None:
            row["state"] = "난이도 측정 중"
            save()
            Xc = X_lgb.copy()
            Xc[row["name"]] = values.astype(str).astype("category")
            row["residual_delta"] = score.residual_auc(Xc, y, logit, fold) - orig
            row["C2"] = score.c2_points(row["residual_delta"])
            print(f"C2 {row['name']}: delta {row['residual_delta']:+.6f} ({row['C2']}점)", flush=True)
        row["max_total"] = row["C1"] + row["C2"] + 50
        row["state"] = "학습 대상" if row["max_total"] >= score.PASS_SCORE else "탈락"
        save()


if __name__ == "__main__":
    main()
