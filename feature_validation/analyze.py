"""Feature 검증 큐 결과를 PROTOCOL.md 기준 그대로 판정한다 (학습은 하지 않는다).

정본: experiments/05_feature_validation/PROTOCOL.md 3장 + 변경 기록 "2026-12-21 18:35 — 통과 기준 v2".
이 스크립트는 기준을 새로 만들지 않는다.
  Δ_k   = (후보 실행 Fold k AUC) − (비교 대상 Fold k AUC)   [fold_results.csv 의 final_valid_auc]
  ΔOOF  = OOF AUC 차이                                       [run_metadata.json 의 final.oof_auc]
  NULL_ABS_OOF  = 가짜 Feature 2개(null_F11, null_F20)의 |ΔOOF| 중 최댓값 (1단계, 기준 실행 대비)
  NULL_ABS_MEAN = 가짜 Feature 2개의 |Fold 평균 Δ| 중 최댓값
  v2 조건
    (1) 5개 Fold 모두 Δ_k > 0
    (2) ΔOOF > NULL_ABS_OOF
    (3) Fold 평균 Δ > NULL_ABS_MEAN
    (4) 두 실행의 oof_predictions.csv 를 id 로 맞춘 짝지은 DeLong 검정 (후보 > 비교 대상), 단측 p < 0.01
  1·2단계 통과: 조건 1~4 모두.  3단계 채택: 조건 1·2·4 (NULL_ABS_OOF 는 1단계 seed 42 값을 빌려 씀).
  부등호는 모두 엄격(>, <)이다. Δ가 정확히 0이면 양수가 아니다.
  학습 설정(run_config.json)·분할 seed·추가 Feature 이름이 기대와 다른 실행은 판정에 쓰지 않는다("확인필요").

사용:
  python feature_validation/analyze.py stage1
  python feature_validation/analyze.py stage1b    # 나머지 후보 4개. 잡음 기준선 = 가짜 Feature 3개(null_F11, null_F20, null_CC018)
  python feature_validation/analyze.py stage2 --full <전부 넣은 실행> --drop F11=<F11만 뺀 실행> --drop F20=<...>
  python feature_validation/analyze.py stage2 --full <둘 다 넣은 실행> --single F11=<stage1/F11> --single F20=<stage1/F20>
  python feature_validation/analyze.py stage3 --baseline <seed 2027 기준 실행> --final <seed 2027 최종 조합 실행>

실행 지정(<...>)은 catboost_cv_* 폴더 자체이거나, 그 폴더를 담은 상위 폴더(예: stage2/full)다.
상위 폴더면 run_queue.py 와 같은 규칙으로 status == completed 인 catboost_cv_* 를 고른다
(_incomplete_ 로 시작하는 폴더는 무시). 상대 경로는 현재 폴더 → --root → 프로젝트 폴더 순으로 찾는다.

출력: 화면 표 + <root>/analysis/<단계>_results.csv, <단계>_results.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = ROOT / "experiments" / "05_feature_validation"
DEFAULT_BASELINE = ROOT / "experiments" / "04_catboost_baseline"
PROTOCOL_VERSION = "v2"
PROTOCOL_VERSION_1B = "v2-1b"
N_FOLDS = 5
OOF_MATCH_TOL = 1e-9
DELONG_ALPHA = 0.01

# run_queue.py 의 EXPECTED_CATBOOST 와 같은 값 (PROTOCOL 1장 고정 조건). nrows 는 None 이어야 한다.
EXPECTED_CATBOOST = {"iterations": 4000, "learning_rate": 0.08, "depth": 6, "l2_leaf_reg": 3.0,
                     "early_stopping_rounds": 200, "random_seed": 42, "use_best_model": True}

# 1단계 실행 이름(run_queue.py STAGES["stage1"])과 기대하는 추가 Feature
STAGE1_CANDIDATES = [
    ("F11", "burnout_minus_engagement"),
    ("F12", "strain_balance_index"),
    ("F20", "burnout_to_support_ratio"),
    ("F21", "overtime_unbuffered"),
    ("F04", "avg_years_per_company"),
]
STAGE1_NULLS = [
    ("null_F11", "null_perm_burnout_minus_engagement"),
    ("null_F20", "null_perm_burnout_to_support_ratio"),
]
# 1b단계 (run_queue.py STAGES["stage1b"]). 추가 Feature 이름은 run_config.json 의 extra_features 로 확인한다.
STAGE1B_CANDIDATES = [
    ("F03", "job_change_rate"),
    ("F05", "promo_stagnation_ratio"),
    ("F15", "ai_risk_z_within_role"),     # Fold마다 학습 Fold 통계로 계산 (data_report 열 목록에는 없음)
    ("CC018", "dept_x_ai_tools"),         # 범주형
]
STAGE1B_EXTRA_NULLS = [("stage1b", "null_CC018", "null_perm_dept_x_ai_tools")]   # 범주형 가짜 Feature

_OOF_CACHE: dict = {}


# ---------------------------------------------------------------- DeLong (Sun & Xu 2014, O(n log n))

def fast_delong(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """같은 표본에서 두 예측의 AUC를 짝지어 비교한다. H1: AUC(a) > AUC(b), 단측 p.

    Sun & Xu (2014) "Fast Implementation of DeLong's Algorithm": 중간 순위(midrank)로 구조 성분을 구해
    공분산을 계산한다. 순위 계산이 정렬 한 번이라 O(n log n).
    """
    y = np.asarray(y).astype(int)
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if m == 0 or n == 0:
        raise ValueError("양성 또는 음성 표본이 없습니다.")
    preds = np.vstack([np.asarray(pred_a, dtype=float), np.asarray(pred_b, dtype=float)])
    X, Y = preds[:, pos], preds[:, ~pos]
    tx = np.vstack([rankdata(X[i]) for i in range(2)])
    ty = np.vstack([rankdata(Y[i]) for i in range(2)])
    tz = np.vstack([rankdata(np.concatenate([X[i], Y[i]])) for i in range(2)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n          # 양성 표본별 구조 성분
    v10 = 1.0 - (tz[:, m:] - ty) / m    # 음성 표본별 구조 성분
    S = np.cov(v01) / m + np.cov(v10) / n
    var = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    delta = float(aucs[0] - aucs[1])
    if var <= 0.0:
        # 두 예측의 순위가 완전히 같으면 차이의 분산이 0이다. Δ=0이면 증거가 없으므로 z=0, p=0.5.
        se = 0.0
        z = 0.0 if delta == 0.0 else math.copysign(math.inf, delta)
    else:
        se = math.sqrt(var)
        z = delta / se
    return {"auc_treatment": float(aucs[0]), "auc_reference": float(aucs[1]), "delta_auc": delta,
            "se": se, "z": z, "p_one_sided": float(norm.sf(z)), "n": int(len(y)), "n_pos": m, "n_neg": n}


# ---------------------------------------------------------------- 실행 폴더 읽기

def _completed(run_dir: Path) -> bool:
    meta = run_dir / "run_metadata.json"
    if not meta.exists():
        return False
    try:
        return json.loads(meta.read_text(encoding="utf-8")).get("status") == "completed"
    except (json.JSONDecodeError, OSError):
        return False


def resolve_run(spec, root: Path):
    """실행 지정을 (완료된 catboost_cv 폴더 또는 None, 찾은 경로, 사유)로 바꾼다."""
    p = Path(spec)
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, root / p, ROOT / p]
    path = next((c for c in candidates if c.exists()), None)
    if path is None:
        return None, str(candidates[1] if not p.is_absolute() else p), "폴더 없음 (아직 시작 전)"
    path = path.resolve()
    if (path / "run_metadata.json").exists():
        if _completed(path):
            return path, str(path), ""
        return None, str(path), "run_metadata.json 의 status 가 completed 아님 (실행 중이거나 중단)"
    for d in sorted(path.glob("catboost_cv_*")):   # run_queue.completed_dir 와 같은 규칙
        if d.is_dir() and _completed(d):
            return d, str(path), ""
    return None, str(path), "완료된 catboost_cv_* 폴더 없음 (실행 중이거나 미시작)"


def load_oof(run_dir: Path):
    """oof_predictions.csv 를 id 순으로 정렬한 (id, y_true, pred) 배열. 없으면 None."""
    key = str(run_dir)
    if key not in _OOF_CACHE:
        f = run_dir / "oof_predictions.csv"
        if not f.exists():
            _OOF_CACHE[key] = None
        else:
            df = pd.read_csv(f, usecols=["id", "y_true", "pred"]).sort_values("id", kind="mergesort")
            _OOF_CACHE[key] = (df["id"].to_numpy(), df["y_true"].to_numpy(), df["pred"].to_numpy(dtype=float))
    return _OOF_CACHE[key]


def check_config(run_dir: Path, meta: dict) -> tuple:
    """run_config.json 의 학습 설정이 PROTOCOL 고정 조건과 같은지 확인한다 (run_queue.check_config 와 같은 항목).
    돌려주는 값: (문제 목록, 추가 Feature 이름 목록).
    추가 Feature 이름은 run_config.json 의 config.data.extra_features 를 기준으로 한다 (run_queue.check_config 와 같음).
    Fold별 통계 Feature(F15)는 data_report.numeric_cols·categorical_cols 에 나오지 않고, 범주형 Feature(CC018)는
    categorical_cols 에 들어가므로 열 목록으로는 확인하지 않는다.
    분할 seed·기대 Feature 이름과의 비교는 compare 에서 따로 한다."""
    f = run_dir / "run_config.json"
    meta_extra = meta.get("data_report", {}).get("extra_features")
    if not f.exists():
        return ["run_config.json 없음"], list(meta_extra or [])
    cfg = json.loads(f.read_text(encoding="utf-8"))
    cb = cfg.get("config", {}).get("catboost", {})
    problems = [f"catboost.{k}={cb.get(k)} (기대 {v})" for k, v in EXPECTED_CATBOOST.items() if cb.get(k) != v]
    if "nrows" not in cfg:
        problems.append("nrows 기록 없음 (기대 None)")
    elif cfg["nrows"] is not None:
        problems.append(f"nrows={cfg['nrows']} (기대 None)")
    extra = list(cfg.get("config", {}).get("data", {}).get("extra_features") or [])
    if meta_extra is not None and list(meta_extra) != extra:
        problems.append(f"추가 Feature 기록 불일치 (run_config {extra}, run_metadata {list(meta_extra)})")
    return problems, extra


def load_run(spec, root: Path, label: str) -> dict:
    run_dir, where, reason = resolve_run(spec, root)
    info = {"label": label, "spec": str(spec), "location": where, "completed": run_dir is not None,
            "incomplete_reason": reason}
    if run_dir is None:
        return info
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    folds = pd.read_csv(run_dir / "fold_results.csv").sort_values("fold")
    fold_auc = {int(r.fold): float(r.final_valid_auc) for r in folds.itertuples()}
    oof_meta = float(meta["final"]["oof_auc"])
    oof = load_oof(run_dir)
    oof_re = None if oof is None else float(roc_auc_score(oof[1], oof[2]))
    config_problems, extra = check_config(run_dir, meta)
    imp = []
    imp_file = run_dir / "feature_importance.csv"
    if imp_file.exists():
        fi = pd.read_csv(imp_file)
        n_features = int(len(fi))
        for feat in extra:
            row = fi[fi["feature"] == feat]
            if len(row):
                r = row.iloc[0]
                imp.append({"feature": feat, "rank": int(r["rank"]), "n_features": n_features,
                            "importance_mean": float(r["importance_mean"]),
                            "importance_std": float(r["importance_std"])})
            else:
                imp.append({"feature": feat, "rank": None, "n_features": n_features,
                            "importance_mean": None, "importance_std": None})
    info.update({
        "run_dir": str(run_dir),
        "config_problems": config_problems,
        "cv_random_state": meta.get("config", {}).get("cv", {}).get("random_state"),
        "extra_features": extra,
        "fold_auc": fold_auc,
        "fold_valid_rows": {int(r.fold): int(r.valid_rows) for r in folds.itertuples()},
        "fold_best_iteration": {int(r.fold): int(r.best_iteration) for r in folds.itertuples()},
        "best_iteration_mean": float(folds["best_iteration"].mean()),
        "fold_train_seconds_sum": float(folds["train_seconds"].sum()),
        "total_seconds": meta.get("total_seconds"),
        "oof_auc": oof_meta,
        "oof_file_present": oof is not None,
        "oof_auc_recomputed": oof_re,
        "oof_auc_abs_diff": None if oof_re is None else abs(oof_re - oof_meta),
        "oof_match": None if oof_re is None else abs(oof_re - oof_meta) < OOF_MATCH_TOL,
        "extra_feature_importance": imp,
    })
    return info


# ---------------------------------------------------------------- 비교와 판정

def deltas(treat: dict, ref: dict) -> dict:
    """Δ_k, Fold 평균 Δ, ΔOOF, 양수 Fold 수. 두 실행 모두 완료일 때만 부른다."""
    notes = []
    folds = list(range(1, N_FOLDS + 1))
    missing = [k for k in folds if k not in treat["fold_auc"] or k not in ref["fold_auc"]]
    if missing:
        notes.append(f"Fold {missing} 결과 없음")
    if treat["cv_random_state"] != ref["cv_random_state"]:
        notes.append(f"분할 seed 불일치 (후보 {treat['cv_random_state']}, 비교 대상 {ref['cv_random_state']})")
    rows_diff = [k for k in folds if treat["fold_valid_rows"].get(k) != ref["fold_valid_rows"].get(k)]
    if rows_diff:
        notes.append(f"Fold {rows_diff} 검증 행 수 불일치")
    d = {k: treat["fold_auc"][k] - ref["fold_auc"][k] for k in folds if k not in missing}
    vals = list(d.values())
    return {
        "delta_fold": d,
        "delta_mean": sum(vals) / len(vals) if vals else None,
        "n_positive": sum(1 for v in vals if v > 0),
        "n_zero": sum(1 for v in vals if v == 0),
        "delta_oof": treat["oof_auc"] - ref["oof_auc"],
        "structural_notes": notes,
    }


def paired_delong(treat: dict, ref: dict) -> tuple:
    """두 실행의 OOF 를 id 로 맞춰 DeLong 검정. (결과 dict 또는 None, 문제 목록)."""
    a, b = load_oof(Path(treat["run_dir"])), load_oof(Path(ref["run_dir"]))
    problems = []
    if a is None:
        problems.append(f"{treat['label']} oof_predictions.csv 없음")
    if b is None:
        problems.append(f"{ref['label']} oof_predictions.csv 없음")
    if problems:
        return None, problems
    if len(a[0]) != len(b[0]) or not np.array_equal(a[0], b[0]):
        return None, [f"OOF id 불일치 (후보 {len(a[0])}행, 비교 대상 {len(b[0])}행)"]
    if len(np.unique(a[0])) != len(a[0]):
        return None, ["OOF id 중복"]
    if not np.array_equal(a[1], b[1]):
        return None, ["OOF y_true 불일치 (같은 id 인데 타깃이 다름)"]
    return fast_delong(a[1], a[2], b[2]), []


def judge(dl: dict, null: dict, with_mean: bool) -> dict:
    """PROTOCOL v2 조건. null = {"available": bool, "NULL_ABS_OOF": .., "NULL_ABS_MEAN": ..}."""
    c1 = dl["n_positive"] == N_FOLDS and len(dl["delta_fold"]) == N_FOLDS
    dlg = dl.get("delong")
    c4 = None if dlg is None else dlg["p_one_sided"] < DELONG_ALPHA
    out = {"cond1_all_folds_positive": c1, "cond4_delong_p_lt_alpha": c4}
    if null["available"]:
        out["threshold_oof"] = null["NULL_ABS_OOF"]
        out["cond2_delta_oof_gt_threshold"] = dl["delta_oof"] > null["NULL_ABS_OOF"]
        conds = {1: c1, 2: out["cond2_delta_oof_gt_threshold"]}
        if with_mean:
            out["threshold_mean"] = null["NULL_ABS_MEAN"]
            out["cond3_delta_mean_gt_threshold"] = dl["delta_mean"] > null["NULL_ABS_MEAN"]
            conds[3] = out["cond3_delta_mean_gt_threshold"]
        conds[4] = c4
        failed = [k for k, c in conds.items() if c is False]
        if failed:
            out["verdict"], out["note"] = "탈락", f"조건 {failed} 불충족"
        elif c4 is None:   # DeLong 을 계산하지 못함 (OOF 파일 문제). compare 에서 '확인필요'로 바뀐다.
            out["verdict"], out["note"] = "보류", "조건 4(DeLong) 계산 불가"
        else:
            out["verdict"], out["note"] = "통과", ""
    else:
        out.update({"threshold_oof": None, "cond2_delta_oof_gt_threshold": None})
        if with_mean:
            out.update({"threshold_mean": None, "cond3_delta_mean_gt_threshold": None})
        out["verdict"] = "보류"
        # 문턱(|x|의 최댓값) >= 0 이므로 아래에 걸리면 NULL 값과 무관하게 불충족이 확정된다 (판정은 지시대로 보류 유지).
        sure_fail = []
        if not c1:
            sure_fail.append(1)
        if dl["delta_oof"] <= 0:
            sure_fail.append(2)
        if with_mean and dl["delta_mean"] <= 0:
            sure_fail.append(3)
        if c4 is False:
            sure_fail.append(4)
        out["note"] = f"NULL 기준선 미확정 ({null.get('reason', '')})"
        if sure_fail:
            out["note"] += f"; 조건 {sure_fail}은 NULL 값과 무관하게 불충족 (탈락 확정적)"
    return out


def compare(name: str, role: str, treat: dict, ref: dict, null: dict | None, with_mean: bool,
            expected_features=None, expected_cv_seed=None) -> dict:
    """비교 1건. 입력 자체가 의심스러우면(학습 설정·분할·Feature 불일치, OOF 문제) 판정을 '확인필요'로 둔다."""
    row = {"name": name, "role": role, "treatment": treat, "reference": ref}
    if not treat["completed"] or not ref["completed"]:
        who = []
        if not treat["completed"]:
            who.append(f"{treat['label']}: {treat['incomplete_reason']}")
        if not ref["completed"]:
            who.append(f"{ref['label']}: {ref['incomplete_reason']}")
        row.update({"status": "미완료", "verdict": "미완료", "note": " / ".join(who), "input_issues": []})
        return row
    dl = deltas(treat, ref)
    dlg, dlg_problems = paired_delong(treat, ref)
    dl["delong"] = dlg
    row.update(dl)
    row["status"] = "완료"
    notes = list(dl["structural_notes"]) + dlg_problems
    if expected_features is not None and list(treat["extra_features"]) != list(expected_features):
        notes.append(f"추가 Feature 가 기대와 다름 (기대 {list(expected_features)}, 실제 {treat['extra_features']})")
    for r in (treat, ref):
        for p in r.get("config_problems", []):
            notes.append(f"{r['label']} 학습 설정 다름: {p}")
        if r.get("oof_match") is False:
            notes.append(f"{r['label']} OOF AUC 재계산 불일치 ({r['oof_auc_abs_diff']:.3e})")
        if expected_cv_seed is not None and r["cv_random_state"] != expected_cv_seed:
            notes.append(f"{r['label']} 분할 seed {r['cv_random_state']} (기대 {expected_cv_seed})")
    if dlg is not None and abs(dlg["delta_auc"] - dl["delta_oof"]) > 1e-6:
        notes.append(f"DeLong ΔAUC({dlg['delta_auc']:+.3e})와 메타 ΔOOF({dl['delta_oof']:+.3e})가 다름")
    row["input_issues"] = list(notes)
    if null is None:   # 가짜 Feature 자신: 판정 없이 Δ만 기록
        row["verdict"] = "기준선"
    else:
        row.update(judge(dl, null, with_mean))
        if row.get("note"):
            notes.insert(0, row["note"])
    if row["input_issues"]:
        row["verdict_before_issue_check"] = row["verdict"]
        row["verdict"] = "확인필요"
    row["note"] = "; ".join(notes)
    return row


def null_baseline(null_rows: list) -> dict:
    done = [r for r in null_rows if r["status"] == "완료"]
    bad = [r["name"] for r in done if r["verdict"] != "기준선"]
    out = {"n_completed": len(done), "n_required": len(null_rows),
           "sources": {r["name"]: {"delta_oof": r.get("delta_oof"), "delta_mean": r.get("delta_mean"),
                                   "abs_delta_oof": None if r.get("delta_oof") is None else abs(r["delta_oof"]),
                                   "abs_delta_mean": None if r.get("delta_mean") is None else abs(r["delta_mean"]),
                                   "delong": r.get("delong"),
                                   "status": r["status"], "verdict": r["verdict"], "note": r.get("note", "")}
                       for r in null_rows}}
    if len(done) == len(null_rows) and done and not bad:
        out.update({"available": True, "reason": "",
                    "NULL_ABS_OOF": max(abs(r["delta_oof"]) for r in done),
                    "NULL_ABS_MEAN": max(abs(r["delta_mean"]) for r in done),
                    # 참고용 (v1 정의, 판정에는 쓰지 않음)
                    "NULL_OOF_signed_max": max(r["delta_oof"] for r in done),
                    "NULL_MEAN_signed_max": max(r["delta_mean"] for r in done)})
    else:
        reason = []
        if len(done) < len(null_rows):
            reason.append(f"가짜 Feature {len(done)}/{len(null_rows)}개만 완료")
        if bad:
            reason.append(f"가짜 Feature 입력 확인필요: {bad}")
        out.update({"available": False, "reason": ", ".join(reason), "NULL_ABS_OOF": None, "NULL_ABS_MEAN": None,
                    "NULL_OOF_signed_max": None, "NULL_MEAN_signed_max": None})
    return out


def stage1_nulls(root: Path, baseline: dict, extra_nulls=()) -> tuple:
    """가짜 Feature 비교와 잡음 기준선. extra_nulls = [(단계 폴더, 이름, Feature)] (1b단계의 null_CC018 등)."""
    rows = []
    for folder, name, feat in [("stage1", n, f) for n, f in STAGE1_NULLS] + list(extra_nulls):
        t = load_run(root / folder / name, root, name)
        rows.append(compare(name, "null", t, baseline, None, True, [feat], expected_cv_seed=42))
    return rows, null_baseline(rows)


# ---------------------------------------------------------------- 출력

def fmt(v, nd=7, sign=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "O" if v else "X"
    if isinstance(v, float):
        return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return str(v)


def fmt_p(p):
    return "-" if p is None else f"{p:.3g}"


def flat_row(stage: str, generated_at: str, r: dict, version: str = PROTOCOL_VERSION) -> dict:
    t, ref = r["treatment"], r["reference"]
    dlg = r.get("delong") or {}
    out = {"protocol_version": version, "generated_at": generated_at,
           "stage": stage, "name": r["name"], "role": r["role"], "status": r["status"], "verdict": r["verdict"],
           "verdict_before_issue_check": r.get("verdict_before_issue_check"), "note": r.get("note", ""),
           "treatment_run": t.get("run_dir") or t.get("location"), "reference_run": ref.get("run_dir") or ref.get("location"),
           "treatment_extra_features": ",".join(t.get("extra_features", []))}
    for k in range(1, N_FOLDS + 1):
        out[f"treat_fold{k}_auc"] = t.get("fold_auc", {}).get(k)
        out[f"ref_fold{k}_auc"] = ref.get("fold_auc", {}).get(k)
        out[f"delta_fold{k}"] = r.get("delta_fold", {}).get(k)
    out.update({
        "delta_mean": r.get("delta_mean"), "n_positive_folds": r.get("n_positive"), "n_zero_folds": r.get("n_zero"),
        "treat_oof_auc": t.get("oof_auc"), "treat_oof_auc_recomputed": t.get("oof_auc_recomputed"),
        "treat_oof_match": t.get("oof_match"),
        "ref_oof_auc": ref.get("oof_auc"), "ref_oof_auc_recomputed": ref.get("oof_auc_recomputed"),
        "ref_oof_match": ref.get("oof_match"),
        "delta_oof": r.get("delta_oof"),
        "delong_delta_auc": dlg.get("delta_auc"), "delong_se": dlg.get("se"), "delong_z": dlg.get("z"),
        "delong_p_one_sided": dlg.get("p_one_sided"), "delong_n": dlg.get("n"), "delong_alpha": DELONG_ALPHA,
        "NULL_ABS_OOF": r.get("_NULL_ABS_OOF"), "NULL_ABS_MEAN": r.get("_NULL_ABS_MEAN"),
        "threshold_oof": r.get("threshold_oof"), "threshold_mean": r.get("threshold_mean"),
        "cond1_all_folds_positive": r.get("cond1_all_folds_positive"),
        "cond2_delta_oof_gt_threshold": r.get("cond2_delta_oof_gt_threshold"),
        "cond3_delta_mean_gt_threshold": r.get("cond3_delta_mean_gt_threshold"),
        "cond4_delong_p_lt_alpha": r.get("cond4_delong_p_lt_alpha"),
        "treat_config_problems": "; ".join(t.get("config_problems", [])),
        "ref_config_problems": "; ".join(ref.get("config_problems", [])),
        "treat_best_iteration_mean": t.get("best_iteration_mean"), "ref_best_iteration_mean": ref.get("best_iteration_mean"),
        "treat_fold_train_seconds_sum": t.get("fold_train_seconds_sum"), "treat_total_seconds": t.get("total_seconds"),
        "treat_cv_random_state": t.get("cv_random_state"),
        "treat_extra_feature_importance": "; ".join(
            f"{i['feature']}: rank {i['rank']}/{i['n_features']}, mean {i['importance_mean']}, std {i['importance_std']}"
            for i in t.get("extra_feature_importance", [])),
    })
    return out


def print_table(title: str, rows: list, with_mean: bool):
    print(f"\n=== {title} ===")
    w = max(10, max((len(r["name"]) for r in rows), default=0) + 1)   # 이름 열 너비 (1단계는 10 그대로)
    head = (f"{'이름':<{w}}{'역할':<10}{'상태':<6}" + "".join(f"{'Δ' + str(k):>12}" for k in range(1, N_FOLDS + 1))
            + f"{'평균Δ':>12}{'양수':>5}{'ΔOOF':>12}{'DeLong p':>10}{'조건1':>6}{'조건2':>6}"
            + (f"{'조건3':>6}" if with_mean else "") + f"{'조건4':>6}  판정")
    print(head)
    for r in rows:
        line = f"{r['name']:<{w}}{r['role']:<10}{r['status']:<6}"
        if r["status"] != "완료":
            print(line + f"  {r.get('note', '')}")
            continue
        dlg = r.get("delong") or {}
        line += "".join(f"{fmt(r['delta_fold'].get(k)):>12}" for k in range(1, N_FOLDS + 1))
        line += f"{fmt(r['delta_mean']):>12}{r['n_positive']:>4}/5{fmt(r['delta_oof']):>12}"
        line += f"{fmt_p(dlg.get('p_one_sided')):>10}"
        line += f"{fmt(r.get('cond1_all_folds_positive')):>6}{fmt(r.get('cond2_delta_oof_gt_threshold')):>6}"
        if with_mean:
            line += f"{fmt(r.get('cond3_delta_mean_gt_threshold')):>6}"
        line += f"{fmt(r.get('cond4_delong_p_lt_alpha')):>6}"
        line += f"  {r['verdict']}"
        print(line)
    print("\n-- DeLong 검정 (짝지은 OOF, H1: 후보 AUC > 비교 대상 AUC, 단측) --")
    for r in rows:
        dlg = r.get("delong")
        if dlg:
            print(f"{r['name']:<10} ΔAUC {dlg['delta_auc']:+.4e}  SE {dlg['se']:.4e}  z {dlg['z']:+.3f}"
                  f"  p {dlg['p_one_sided']:.4g}  (n={dlg['n']:,}, 양성 {dlg['n_pos']:,})")
    print("\n-- 실행별 세부 (비교에 쓰인 실행, 위에 출력한 비교 기준 제외) --")
    seen = set()
    for t in [x for r in rows for x in (r["treatment"], r["reference"])]:
        if not t["completed"] or t["run_dir"] in seen or t["label"] in ("baseline", "stage1_baseline"):
            continue
        seen.add(t["run_dir"])
        imp = ", ".join(f"{i['feature']} {i['rank']}위/{i['n_features']} ({fmt(i['importance_mean'], 3, False)})"
                        for i in t["extra_feature_importance"]) or "-"
        oofchk = "-" if t["oof_match"] is None else ("일치" if t["oof_match"] else "불일치")
        cfg = "설정 일치" if not t["config_problems"] else "설정 다름"
        print(f"{t['label']:<16} OOF {fmt(t['oof_auc'], 6, False)} (재계산 {fmt(t['oof_auc_recomputed'], 6, False)}, {oofchk})"
              f" | BestIter 평균 {t['best_iteration_mean']:.1f} | Fold 학습시간 합 {t['fold_train_seconds_sum']:,.0f}초"
              f" | 분할 seed {t['cv_random_state']} | {cfg} | 추가 Feature 중요도: {imp}")
    notes = [(r["name"], r["note"]) for r in rows if r.get("note") and r["status"] == "완료"]
    if notes:
        print("\n-- 판정 비고 --")
        for n, note in notes:
            print(f"{n:<10} {note}")


def write_outputs(root: Path, stage: str, payload: dict, rows: list):
    out_dir = root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = payload["generated_at"]
    pd.DataFrame([flat_row(stage, gen, r, payload["protocol_version"]) for r in rows]).to_csv(out_dir / f"{stage}_results.csv", index=False,
                                                                encoding="utf-8-sig")
    (out_dir / f"{stage}_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                                   encoding="utf-8")
    print(f"\n저장: {out_dir / (stage + '_results.csv')}\n저장: {out_dir / (stage + '_results.json')}")


def attach_null(rows: list, null: dict):
    for r in rows:
        r["_NULL_ABS_OOF"], r["_NULL_ABS_MEAN"] = null.get("NULL_ABS_OOF"), null.get("NULL_ABS_MEAN")


def print_null(null: dict, title: str = "1단계 가짜 Feature, 기준 실행 대비"):
    print(f"\n-- 잡음 기준선 ({title}) --")
    for name, s in null["sources"].items():
        p = (s.get("delong") or {}).get("p_one_sided")
        print(f"{name:<10} {s['status']:<6} ΔOOF {fmt(s['delta_oof'])}  Fold 평균Δ {fmt(s['delta_mean'])}"
              f"  DeLong p {fmt_p(p)}"
              + (f"  [{s['verdict']}] {s['note']}" if s["verdict"] == "확인필요" else ""))
    if null["available"]:
        print(f"NULL_ABS_OOF  = max|ΔOOF|       = {fmt(null['NULL_ABS_OOF'], sign=False)}  (조건 2 문턱)")
        print(f"NULL_ABS_MEAN = max|Fold 평균Δ| = {fmt(null['NULL_ABS_MEAN'], sign=False)}  (조건 3 문턱)")
    else:
        print(f"NULL 미확정: {null['reason']} -> 최종 판정 보류")


def base_payload(stage: str, args, baseline: dict, version: str = PROTOCOL_VERSION) -> dict:
    return {"protocol_version": version, "stage": stage,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "protocol": str(Path(args.root) / "PROTOCOL.md"), "command": " ".join(sys.argv),
            "criteria": {"cond1": "5개 Fold 모두 Δ_k > 0", "cond2": "ΔOOF > NULL_ABS_OOF",
                         "cond3": "Fold 평균 Δ > NULL_ABS_MEAN (1·2단계만)",
                         "cond4": f"짝지은 DeLong 단측 p < {DELONG_ALPHA}"},
            "expected_catboost": EXPECTED_CATBOOST, "oof_match_tolerance": OOF_MATCH_TOL, "baseline": baseline}


def print_baseline(b: dict):
    if not b["completed"]:
        print(f"[경고] 비교 기준 실행이 완료 상태가 아님: {b['location']} ({b['incomplete_reason']})")
        return
    oofchk = "-" if b["oof_match"] is None else ("일치" if b["oof_match"] else "불일치")
    print(f"비교 기준: {b['run_dir']}")
    print("  Fold AUC: " + ", ".join(f"{k}={b['fold_auc'][k]:.6f}" for k in sorted(b["fold_auc"]))
          + f" | OOF {b['oof_auc']:.6f} (재계산 {fmt(b['oof_auc_recomputed'], 6, False)}, {oofchk})"
          + f" | 분할 seed {b['cv_random_state']}")
    if b["config_problems"]:
        print(f"  [확인필요] 기준 실행 학습 설정 다름: {b['config_problems']} -> 이 기준과의 비교는 모두 확인필요")
    else:
        print("  학습 설정: PROTOCOL 고정 조건과 일치")


# ---------------------------------------------------------------- 단계별

def parse_pairs(items, flag):
    out = []
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"{flag} 형식은 이름=실행경로 입니다: {it}")
        n, p = it.split("=", 1)
        out.append((n.strip(), p.strip()))
    return out


def determinism_section(root: Path, baseline: dict):
    det_file = root / "stage1" / "determinism" / "determinism_fold1.json"
    det = json.loads(det_file.read_text(encoding="utf-8")) if det_file.exists() else None
    print("\n-- 0단계 재현성 (Fold 1) --")
    if det is None:
        print(f"미완료: {det_file} 없음")
        return det, det_file
    # determinism_check.py 는 rerun_best_iteration 에 CatBoost get_best_iteration()(0부터 셈)을 저장한다.
    # 새 버전은 rerun_best_iteration_1based 도 저장한다. 없으면(이전 JSON) +1 해서 맞춘다.
    # 기준 실행 fold_results.csv 의 best_iteration 은 1부터 센 값이다(catboost_pipeline/trainer.py).
    iter_1b = det.get("rerun_best_iteration_1based")
    iter_src = "rerun_best_iteration_1based"
    if iter_1b is None:
        iter_1b, iter_src = det["rerun_best_iteration"] + 1, "rerun_best_iteration + 1"
    print(f"JSON 원값: 기준 {det['reference_auc']:.16f} (iter {det['reference_best_iteration']}) / 재실행 {det['rerun_auc']:.16f}"
          f" (iter {det['rerun_best_iteration']}, 0부터) / identical {det['identical']}")
    if baseline["completed"] and 1 in baseline["fold_auc"]:
        ref_final, ref_iter = baseline["fold_auc"][1], baseline["fold_best_iteration"][1]
        det["aligned_check"] = {
            "baseline_fold1_final_valid_auc": ref_final,
            "rerun_auc_minus_baseline_final_valid_auc": det["rerun_auc"] - ref_final,
            "baseline_fold1_best_iteration_1based": ref_iter,
            "rerun_best_iteration_1based": iter_1b,
            "rerun_best_iteration_1based_source": iter_src,
            "identical_aligned": det["rerun_auc"] == ref_final and iter_1b == ref_iter,
        }
        a = det["aligned_check"]
        print(f"같은 정의로 맞춘 비교: 기준 final_valid_auc {ref_final:.16f}, 차이 {a['rerun_auc_minus_baseline_final_valid_auc']:.3e}"
              f" / best iteration(1부터) 기준 {ref_iter}, 재실행 {iter_1b} ({iter_src}) / 동일 {a['identical_aligned']}")
    return det, det_file


def _single_add_stage(args, stage: str, folder: str, candidates, extra_nulls, title: str, version: str,
                      null_title: str = "1단계 가짜 Feature, 기준 실행 대비"):
    """1단계·1b단계 공통: 기준 실행 대비 후보 하나씩 추가를 조건 1~4로 판정."""
    root = Path(args.root)
    baseline = load_run(args.baseline, root, "baseline")
    print_baseline(baseline)
    det, det_file = determinism_section(root, baseline)
    null_rows, null = stage1_nulls(root, baseline, extra_nulls)
    cand_rows = []
    for name, feat in candidates:
        t = load_run(root / folder / name, root, name)
        cand_rows.append(compare(name, "candidate", t, baseline, null, True, [feat], expected_cv_seed=42))
    rows = null_rows + cand_rows
    attach_null(rows, null)
    print_null(null, null_title)
    print_table(title, rows, True)
    passed = [r["name"] for r in cand_rows if r["verdict"] == "통과"]
    print(f"\n통과 후보: {passed if null['available'] else '보류 (NULL 미확정)'}")
    payload = base_payload(stage, args, baseline, version)
    payload.update({"determinism": det, "determinism_file": str(det_file), "null_baseline": null,
                    "comparisons": rows, "passed_candidates": passed if null["available"] else None})
    write_outputs(root, stage, payload, rows)


def do_stage1(args):
    _single_add_stage(args, "stage1", "stage1", STAGE1_CANDIDATES, (),
                      "1단계: 후보 하나씩 추가 (기준 실행 대비, PROTOCOL v2 조건 1~4)", PROTOCOL_VERSION)


def do_stage1b(args):
    # PROTOCOL "1b단계": 기준 실행·조건 1~4 는 v2 그대로, 잡음 기준선은 가짜 Feature 3개(null_F11, null_F20, null_CC018)
    _single_add_stage(args, "stage1b", "stage1b", STAGE1B_CANDIDATES, STAGE1B_EXTRA_NULLS,
                      "1b단계: 나머지 후보 하나씩 추가 (기준 실행 대비, v2 조건 1~4, 가짜 Feature 3개 기준선)",
                      PROTOCOL_VERSION_1B,
                      "가짜 Feature 3개: stage1 null_F11·null_F20 + stage1b null_CC018(범주형), 기준 실행 대비")


def do_stage2(args):
    root = Path(args.root)
    baseline = load_run(args.baseline, root, "baseline")
    print_baseline(baseline)
    null_rows, null = stage1_nulls(root, baseline)
    full = load_run(args.full, root, "full")
    rows = []
    for name, spec in parse_pairs(args.drop, "--drop"):
        ref = load_run(spec, root, f"drop_{name}")
        rows.append(compare(name, "drop", full, ref, null, True, expected_cv_seed=42))
    for name, spec in parse_pairs(args.single, "--single"):
        ref = load_run(spec, root, f"single_{name}")
        rows.append(compare(name, "single", full, ref, null, True, expected_cv_seed=42))
    final = compare("FULL", "final", full, baseline, null, True, expected_cv_seed=42)
    rows.append(final)
    attach_null(rows, null)
    print_null(null)
    print_table("2단계: 전부 넣은 실행 − 하나 뺀 실행 / 단독 실행, 그리고 최종 조합 − 기준 실행 (조건 1~4)", rows, True)
    removed = [r["name"] for r in rows if r["role"] == "drop" and r["verdict"] == "탈락"]
    if removed:
        print(f"\n조합에서 뺄 후보(하나 뺀 실행 대비 조건 불충족): {removed}"
              " -> 남은 후보만으로 조합 실행을 새로 돌리고, 그 결과로 최종 조건을 다시 판정 (PROTOCOL v2)")
    print(f"최종 조합(기준 실행 대비 조건 1~4): {final['verdict']}")
    payload = base_payload("stage2", args, baseline)
    payload.update({"full_run": full, "null_baseline": null, "null_comparisons": null_rows,
                    "comparisons": rows, "drop_failed": removed, "final_verdict": final["verdict"]})
    write_outputs(root, "stage2", payload, null_rows + rows)


def do_stage3(args):
    root = Path(args.root)
    stage1_base = load_run(args.stage1_baseline, root, "stage1_baseline")
    null_rows, null = stage1_nulls(root, stage1_base)
    base = load_run(args.baseline, root, "baseline_seed2027")
    print_baseline(base)
    final_run = load_run(args.final, root, "final_seed2027")
    row = compare("FINAL", "final", final_run, base, null, False, expected_cv_seed=args.expect_cv_seed)
    rows = [row]
    attach_null(rows, null)
    print_null(null)
    print_table(f"3단계: 분할 seed {args.expect_cv_seed} 최종 조합 − 기준(원본 27개) (조건 1·2·4, NULL_ABS_OOF 는 1단계 값)",
                rows, False)
    print(f"\n3단계 채택 여부: {row['verdict']}")
    payload = base_payload("stage3", args, base)
    payload.update({"stage1_baseline": stage1_base, "null_baseline": null,
                    "null_comparisons": null_rows, "comparisons": rows, "final_verdict": row["verdict"]})
    write_outputs(root, "stage3", payload, null_rows + rows)


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="검증 폴더 (stage1/, analysis/ 의 상위)")
    sub = ap.add_subparsers(dest="stage", required=True)
    s1 = sub.add_parser("stage1")
    s1.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    s1b = sub.add_parser("stage1b")
    s1b.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    s2 = sub.add_parser("stage2")
    s2.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    s2.add_argument("--full", required=True, help="통과 후보 전부를 넣은 실행")
    s2.add_argument("--drop", action="append", help="이름=그 후보만 뺀 실행 (후보 3개 이상일 때, 반복 지정)")
    s2.add_argument("--single", action="append", help="이름=그 후보 단독 실행 (후보 2개일 때, 반복 지정)")
    s3 = sub.add_parser("stage3")
    s3.add_argument("--baseline", required=True, help="seed 2027 기준 실행 (원본 27개)")
    s3.add_argument("--final", required=True, help="seed 2027 최종 조합 실행")
    s3.add_argument("--stage1-baseline", default=str(DEFAULT_BASELINE), help="NULL 기준선 계산용 1단계 기준 실행")
    s3.add_argument("--expect-cv-seed", type=int, default=2027)
    args = ap.parse_args()
    {"stage1": do_stage1, "stage1b": do_stage1b, "stage2": do_stage2, "stage3": do_stage3}[args.stage](args)


if __name__ == "__main__":
    main()
