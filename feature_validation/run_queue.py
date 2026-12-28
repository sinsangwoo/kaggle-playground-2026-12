"""Feature 검증 실행 큐. 한 번에 하나씩, 운영 설정 그대로(run_catboost.py) 실행한다.

사용: python feature_validation/run_queue.py <단계 이름>
- 이미 completed 상태의 실험 폴더가 있는 항목은 건너뛴다 (중단 후 재실행 시 이어서 진행).
- 진행 기록: experiments/05_feature_validation/queue_<단계>.log
"""
import json, subprocess, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "05_feature_validation"

F11, F12, F20, F21, F04 = ("burnout_minus_engagement", "strain_balance_index", "burnout_to_support_ratio",
                           "overtime_unbuffered", "avg_years_per_company")

STAGES = {
    # 1단계: 재현성 확인 + 후보 하나씩 + 가짜 Feature 기준선 (분할 seed 42 = 기준 실행과 같은 Fold)
    "stage1": [
        ("determinism", None),
        ("null_F11", f"null_perm_{F11}"),
        ("F11", F11),
        ("F20", F20),
        ("F12", F12),
        ("F21", F21),
        ("F04", F04),
        ("null_F20", f"null_perm_{F20}"),
    ],
    # 1b단계: 나머지 후보 4개 + 범주형 가짜 Feature (가짜 Feature를 먼저 돌려 판정이 늦어지지 않게 함)
    "stage1b": [
        ("null_CC018", "null_perm_dept_x_ai_tools"),
        ("F03", "job_change_rate"),
        ("F05", "promo_stagnation_ratio"),
        ("F15", "ai_risk_z_within_role"),
        ("CC018", "dept_x_ai_tools"),
    ],
    # 2026-12-27 Feature 발굴: experiments/06_feature_discovery/PROTOCOL.md 순서
    "digit": [
        ("V1", "income_mod1000"),
        ("null_mod1000", "null_perm_income_mod1000"),
        ("V2", "income_mod1000,income_value_cat"),
    ],
    # 1차 평가표 뒤에 추가한 후보 (PROTOCOL.md의 추가 후보 절)
    "develop": [
        ("V3", "income_mod500"),
        ("V4", "income_mod1000,income_mod200"),
    ],
    # 분할을 바꿔 재확인. 실행: python feature_validation/run_queue.py confirm --cv-seed 2027
    "confirm": [
        ("base_s2027", None),
        ("V2_s2027", "income_mod1000,income_value_cat"),
        ("V1_s2027", "income_mod1000"),
    ],
}


# 단계별 결과 폴더 (지정이 없으면 OUT)
STAGE_OUT = {
    "digit": ROOT / "experiments" / "06_feature_discovery",
    "develop": ROOT / "experiments" / "06_feature_discovery",
    "confirm": ROOT / "experiments" / "06_feature_discovery",
}


def log(stage, msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    with open(STAGE_OUT.get(stage, OUT) / f"queue_{stage}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# 판정에 쓸 수 있는 학습 설정 (PROTOCOL v2). 완료된 실행이라도 이와 다르면 재사용하지 않고 큐를 멈춘다.
EXPECTED_CATBOOST = {"iterations": 4000, "learning_rate": 0.08, "depth": 6, "l2_leaf_reg": 3.0,
                     "early_stopping_rounds": 200, "random_seed": 42, "use_best_model": True}


def check_config(run_dir, expected_features, expected_cv_seed):
    """완료된 실행의 run_config.json이 기대 설정과 같은지 확인하고, 다른 항목 목록을 돌려준다."""
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    problems = []
    cb = cfg["config"]["catboost"]
    for k, v in EXPECTED_CATBOOST.items():
        if cb.get(k) != v:
            problems.append(f"catboost.{k}={cb.get(k)} (기대 {v})")
    if cfg.get("nrows") is not None:
        problems.append(f"nrows={cfg.get('nrows')} (기대 None)")
    if cfg["config"]["cv"].get("random_state") != expected_cv_seed:
        problems.append(f"cv.random_state={cfg['config']['cv'].get('random_state')} (기대 {expected_cv_seed})")
    feats = list(cfg["config"]["data"].get("extra_features", []))
    if feats != list(expected_features):
        problems.append(f"extra_features={feats} (기대 {list(expected_features)})")
    return problems


def completed_dir(stage_dir):
    for d in sorted(stage_dir.glob("catboost_cv_*")):
        meta = d / "run_metadata.json"
        if meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("status") == "completed":
            return d
    return None


def cv_seed_from_args(extra_args):
    return int(extra_args[extra_args.index("--cv-seed") + 1]) if "--cv-seed" in extra_args else 42


def keep_awake():
    """이 프로세스가 살아 있는 동안 Windows 절전 진입을 막는다 (프로세스가 끝나면 자동 해제)."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        return True
    except Exception:
        return False


def main():
    stage = sys.argv[1]
    awake = keep_awake()
    extra_args = sys.argv[2:]
    out = STAGE_OUT.get(stage, OUT)
    out.mkdir(parents=True, exist_ok=True)
    log(stage, f"[큐 시작] 절전 방지 신호: {'설정됨' if awake else '설정 실패'}")
    for name, feats in STAGES[stage]:
        run_root = out / stage / name
        run_root.mkdir(parents=True, exist_ok=True)
        if name == "determinism":
            if (run_root / "determinism_fold1.json").exists():
                log(stage, f"[건너뜀] {name}: 이미 결과 있음")
                continue
            cmd = [sys.executable, str(ROOT / "feature_validation" / "determinism_check.py"), str(run_root)]
        else:
            done = completed_dir(run_root)
            if done:
                expected = [f.strip() for f in feats.split(",")] if feats else []
                problems = check_config(done, expected, cv_seed_from_args(extra_args))
                if problems:
                    log(stage, f"[중단] {name}: 완료된 실행 {done.name}의 설정이 기대와 다릅니다: {problems}")
                    raise SystemExit(2)
                log(stage, f"[건너뜀] {name}: 완료된 실행 있음 {done.name} (설정 확인 통과)")
                continue
            expected = [f.strip() for f in feats.split(",")] if feats else []
            resume_dir = None
            for d in sorted(run_root.glob("catboost_cv_*")):
                # 끝나지 못한 이전 시도: 설정이 같고 저장된 Fold가 있으면 이어서 학습, 아니면 이름만 바꿔 보존
                saved = [f for f in d.glob("fold_*") if (f / "model.cbm").exists() and (f / "training_history.csv").exists()]
                if resume_dir is None and saved and (d / "run_config.json").exists() \
                        and not check_config(d, expected, cv_seed_from_args(extra_args)):
                    resume_dir = d
                    log(stage, f"[재개 대상] {name}: {d.name} (저장된 Fold {len(saved)}개, 설정 확인 통과)")
                else:
                    d.rename(d.with_name(f"_incomplete_{datetime.now():%H%M%S}_" + d.name))
            cmd = [sys.executable, str(ROOT / "run_catboost.py"), "--out-root", str(run_root), "--tag", name] + extra_args
            if feats:
                cmd += ["--features", feats]
            if resume_dir is not None:
                cmd += ["--resume", str(resume_dir)]
        log(stage, f"[시작] {name}: {' '.join(cmd)}")
        t = time.perf_counter()
        with open(run_root / "console.txt", "a", encoding="utf-8") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        log(stage, f"[종료] {name}: 종료 코드 {rc}, {time.perf_counter() - t:,.0f}초")
    log(stage, "[큐 완료]")


if __name__ == "__main__":
    main()
