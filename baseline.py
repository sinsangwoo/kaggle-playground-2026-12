"""지금의 기준(baseline). 구성과 점수는 baseline.json에 있다. 새 실험은 모두 이 기준과 비교한다.

    from baseline import oof, compare
    compare(새_예측_logit)              # 기준 대비 AUC 차이와 Fold별 차이

    python baseline.py                  # 저장된 예측으로 점수를 다시 계산해 baseline.json과 맞는지 확인
    python baseline.py --rebuild        # 없는 예측만 학습해서 채운 뒤 확인 (모두 없으면 몇 시간 걸린다)
    python baseline.py --submit         # 기준의 제출 파일을 submissions/baseline.csv로 만든다
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "xgb_study"))
CONFIG = json.loads((ROOT / "baseline.json").read_text(encoding="utf-8"))
KEYS = [m["key"] for m in CONFIG["members"]]
V2_RUN = "experiments/06_feature_discovery/digit/V2"


def oof():
    """기준의 OOF 예측 (logit, train.csv 행 순서)."""
    import study
    return sum(study.load_oof(k) for k in KEYS) / len(KEYS)


def test():
    """기준의 test 예측 (logit, test.csv 행 순서)."""
    import study
    v2 = study.pd.read_csv(next((ROOT / V2_RUN).glob("catboost_cv_*/submission.csv"))).iloc[:, 1].to_numpy()
    return sum(study.logit(v2) if k == "v2" else study.load_oof(f"{k}_test") for k in KEYS) / len(KEYS)


def compare(z, rows=None):
    """새 예측이 기준보다 얼마나 높은가. rows로 볼 행을 제한할 수 있다(예: 개발 구간)."""
    import study
    _, y, fold, *_ = study.load()
    base, m = oof(), study.np.ones(len(y), bool) if rows is None else rows
    diff = lambda s: study.auc(y[s], z[s]) - study.auc(y[s], base[s])
    return {"auc": study.auc(y[m], z[m]), "delta": diff(m), "folds": [diff(m & (fold == k)) for k in range(5)]}


def rebuild():
    """구성 모델의 예측 가운데 없는 것만 만든다. 필요한 순서대로 실행한다."""
    new, old = ROOT / "experiments/08_xgb_reverse/oof", ROOT / "experiments/07_diagnosis_first/oof"
    steps = [
        (ROOT / "experiments/04_catboost_baseline/oof_predictions.csv", None),
        (next((ROOT / V2_RUN).glob("catboost_cv_*/submission.csv"), ROOT / V2_RUN / "없음"),
         ["run_catboost.py", "--features", "income_mod1000,income_value_cat", "--tag", "V2", "--out-root", V2_RUN]),
        (old / "cat_d3_test.npy", ["diagnosis/step3_model_side.py", "cat_d3"]),
        (old / "lgb7_test.npy", ["diagnosis/step3_model_side.py", "lgb7"]),
        (new / "xgb_d3__base_test.npy", ["xgb_study/train.py", "xgb_d3__base"]),
        (new / "xgb_d3__v2_test.npy", ["xgb_study/train.py", "xgb_d3__v2"]),
        (new / "offset_token_test.npy", ["xgb_study/offset.py", "build"]),
        (new / "cat_d3__token_test.npy", ["xgb_study/apply.py"]),
        (new / "xgb_d3__token_test.npy", ["xgb_study/apply.py"]),
    ]
    for path, command in steps:
        if path.exists():
            print("있음", path.relative_to(ROOT))
        elif command is None:
            raise SystemExit(f"{path}가 없습니다. Fold를 나누는 기준이므로 먼저 python run_catboost.py로 만들고 이 위치에 두세요.")
        else:
            print("만드는 중", " ".join(command), flush=True)
            # 08단계 스크립트의 단계 순서 검사는 새 실험용이므로 재생성할 때는 끈다
            subprocess.run([sys.executable, *command], cwd=ROOT, check=True, env={**os.environ, "BASELINE_REBUILD": "1"})


def check():
    import study
    _, y, *_ = study.load()
    got, want = study.auc(y, oof()), CONFIG["scores"]["oof_auc"]
    print(f"{CONFIG['name']}: OOF AUC {got:.6f} (기록 {want:.6f}), Kaggle 공개 {CONFIG['scores']['kaggle_public']}")
    if abs(got - want) > 1e-6:
        raise SystemExit("기록과 다릅니다. 구성 모델의 예측 파일이 바뀌었는지 확인하세요.")


def submit():
    import study
    out = study.pd.read_csv(ROOT / "data" / "sample_submission.csv")
    out[out.columns[1]] = 1 / (1 + study.np.exp(-test()))
    path = ROOT / "submissions" / "baseline.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    print(f"{path.relative_to(ROOT)}: {len(out):,}행")


if __name__ == "__main__":
    if "--rebuild" in sys.argv:
        rebuild()
    check()
    if "--submit" in sys.argv:
        submit()
