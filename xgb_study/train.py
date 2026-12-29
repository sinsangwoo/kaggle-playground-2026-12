"""모델 x Feature 구성을 같은 조건으로 5-Fold 학습한다.

사용: python xgb_study/train.py [--threads 5] <키> [<키> ...]     키: MODELS 이름 + "__" + FEATURES 이름
      예) xgb_d3__base  xgb_d3__v2  cat_d3__new   뒤에 "@2027"을 붙이면 분할 seed를 바꾼다.
- 반복 수는 학습 Fold에서 떼어 둔 5%로 정한다(검증 Fold로 멈추지 않는다). 07단계의 step3와 같은 조건이다.
- Fold가 끝날 때마다 예측을 저장하므로 중단해도 같은 명령으로 이어진다.
"""
import sys
import time
import traceback

import study
from study import OOF, ROOT, auc, load, load_oof, log, np, pd, record, save_oof
from progress import CatBoostProgress, Job

import xgboost as xgb
from catboost import CatBoostClassifier, Pool

import features as F

MODELS = {"xgb_d3": ("XGBoost 깊이 3", 3), "xgb_d6": ("XGBoost 깊이 6", 6), "cat_d3": ("CatBoost 깊이 3", 3)}


class XgbProgress(xgb.callback.TrainingCallback):
    def __init__(self, job):
        self.job = job

    def after_iteration(self, model, epoch, evals_log):
        self.job.step(epoch + 1, evals_log["stop"]["auc"][-1])
        return False


def fit_xgb(depth, A, T, B, fit_i, stop_i, va_i, job, threads):
    params = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=depth, eta=0.03 if depth < 5 else 0.02,
                  min_child_weight=30, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, max_bin=256, seed=42, nthread=threads)
    dtr = xgb.QuantileDMatrix(A.iloc[fit_i], T[fit_i], enable_categorical=True, nthread=threads)
    dst = xgb.QuantileDMatrix(A.iloc[stop_i], T[stop_i], ref=dtr, enable_categorical=True, nthread=threads)
    m = xgb.train(params, dtr, 6000, evals=[(dst, "stop")], early_stopping_rounds=150, verbose_eval=False, callbacks=[XgbProgress(job)])
    n = m.best_iteration + 1
    raw = lambda X: m.predict(xgb.DMatrix(X, enable_categorical=True, nthread=threads), output_margin=True, iteration_range=(0, n))
    return raw(A.iloc[va_i]), raw(B), n, m.get_score(importance_type="total_gain")


def fit_cat(depth, A, T, B, cats, fit_i, stop_i, va_i, job, threads):
    m = CatBoostClassifier(iterations=8000, depth=depth, learning_rate=0.08, l2_leaf_reg=5.0, random_seed=42, eval_metric="AUC",
                           od_type="Iter", od_wait=200, verbose=0, thread_count=threads, allow_writing_files=False)
    m.fit(Pool(A.iloc[fit_i], T[fit_i], cat_features=cats), eval_set=Pool(A.iloc[stop_i], T[stop_i], cat_features=cats),
          use_best_model=True, callbacks=[CatBoostProgress(job)])
    raw = lambda X: m.predict(Pool(X, cat_features=cats), prediction_type="RawFormulaVal")
    return raw(A.iloc[va_i]), raw(B), m.tree_count_, dict(zip(A.columns, m.get_feature_importance()))


def title_of(key):
    name, _, seed = key.partition("@")
    model, feats = name.split("__")
    return f"{MODELS[model][0]} · {F.SETS[feats]['title']}" + (f" (분할 {seed})" if seed else "")


def run(key, threads, job):
    name, _, seed = key.partition("@")
    model, feats = name.split("__")
    title, depth, t0 = title_of(key), MODELS[model][1], time.time()
    X, y, fold, dev, num, cat = load()
    test = pd.read_csv(ROOT / "data" / "test.csv")[list(X.columns)]
    test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(str)
    if seed:
        from sklearn.model_selection import StratifiedKFold
        fold = np.empty(len(y), int)
        for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=int(seed)).split(X, y)):
            fold[v] = k
        reference = load_oof(f"{model}__base@{seed}") if feats != "base" else None
    else:
        reference = load_oof("base")
    out, out_test, gains = np.zeros(len(y)), np.zeros(len(test)), {}
    for k in range(5):
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        saved = OOF / "folds" / f"{key}_{k}.npz"
        job.start_fold(k + 1)
        if saved.exists():
            part = np.load(saved, allow_pickle=True)
            pred, pred_test, trees, gain = part["pred"], part["test"], int(part["trees"]), part["gain"].item()
        else:
            stop = np.random.default_rng(k).random(len(tr)) < 0.05
            A, B, cats = F.build(feats, "xgb" if model.startswith("xgb") else "cat", X, y, tr, test, cat, threads)
            args = (tr[~stop], tr[stop], va, job, threads)
            pred, pred_test, trees, gain = (fit_xgb(depth, A, y, B, *args) if model.startswith("xgb")
                                            else fit_cat(depth, A, y, B, cats, *args))
            saved.parent.mkdir(parents=True, exist_ok=True)
            np.savez(saved, pred=pred.astype(np.float32), test=pred_test.astype(np.float32), trees=trees, gain=gain)
        job.data["iteration"] = int(trees)
        out[va] = pred
        out_test += pred_test / 5
        for c, v in gain.items():
            gains[c] = gains.get(c, 0) + v / 5
        a = auc(y[va], out[va])
        b = auc(y[va], reference[va]) if reference is not None else a
        job.end_fold(k + 1, a, b)
        log(f"{title} Fold {k + 1}/5 AUC {a:.6f} (기준 {b:.6f}, 반복 {trees})")
    save_oof(key, out)
    save_oof(f"{key}_test", out_test)
    total = sum(gains.values())
    if reference is None:
        record("model", title, key=key, auc=auc(y, out), delta=None)
    else:
        up = sum(r["auc"] > r["base"] for r in job.data["results"])
        # 전체 행의 점수는 30% 구간을 포함하므로 여기서는 개발 구간 점수만 남긴다
        rows = dev if not seed else np.ones(len(y), bool)
        base = auc(y[rows], reference[rows])
        record("model", title, key=key, model=model, features=feats, seed=seed or "42", auc=auc(y[rows], out[rows]), delta=auc(y[rows], out[rows]) - base,
               blend=auc(y[rows], (reference + out)[rows]) - base, up=up, minutes=round((time.time() - t0) / 60, 1),
               top={c: round(v / total, 4) for c, v in sorted(gains.items(), key=lambda x: -x[1])[:12]})
    job.finish()


if __name__ == "__main__":
    args, threads = sys.argv[1:], 5
    if args[0] == "--threads":
        threads, args = int(args[1]), args[2:]
    # 원본 27개 → 검증(XGBoost) → 적용(CatBoost) 순서를 지킨다
    study.require("apply" if any(k.startswith("cat") for k in args) else "validate" if any("__base" not in k or "@" in k for k in args) else "xgb")
    todo = [k for k in args if not (OOF / f"{k}_test.npy").exists()]
    jobs = {}
    for k in todo:                       # 차례를 기다리는 학습도 화면에 보이게 먼저 적는다
        jobs[k] = Job(k, title_of(k), folds=5, max_iter=6000 if k.startswith("xgb") else 8000)
        jobs[k].finish("queued")
    for k in todo:
        jobs[k].data.update(status="running", started_ts=time.time(), started=f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}")
        jobs[k].write()
        try:
            run(k, threads, jobs[k])
        except BaseException as e:
            jobs[k].data["error"] = f"{type(e).__name__}: {e}"
            jobs[k].finish("failed")
            traceback.print_exc()
            raise
