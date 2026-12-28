"""같은 설정으로 Fold 1을 다시 학습해, 기준 실행(04_catboost_baseline)의 Fold 1 AUC를 그대로 재현하는지 확인한다.

재현되면: 기준 실행의 Fold별 AUC를 비교 대상으로 그대로 쓸 수 있다.
재현되지 않으면: 같은 설정에서도 AUC가 흔들린다는 뜻이므로, 그 흔들림 폭을 함께 기록한다.
"""
import json, sys, time
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from catboost_pipeline.config import PipelineConfig  # noqa: E402
from catboost_pipeline.data import load_and_prepare  # noqa: E402

REF_AUC_FOLD1 = 0.8358884179614371   # 기준 실행 fold_results.csv의 Fold 1 final_valid_auc (판정에 쓰는 값)
REF_BEST_ITER_FOLD1 = 942          # trainer.py와 같이 1부터 센 값

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
cfg = PipelineConfig()
data = load_and_prepare(cfg.data)
folds = list(StratifiedKFold(cfg.cv.n_splits, shuffle=True, random_state=cfg.cv.random_state).split(data.X, data.y))
tr, va = folds[0]
cat_idx = [data.feature_cols.index(c) for c in data.categorical_cols]
t = time.perf_counter()
m = CatBoostClassifier(**cfg.catboost.to_model_params())
m.fit(Pool(data.X.iloc[tr], data.y[tr], cat_features=cat_idx), eval_set=Pool(data.X.iloc[va], data.y[va], cat_features=cat_idx))
auc = float(roc_auc_score(data.y[va], m.predict_proba(Pool(data.X.iloc[va], cat_features=cat_idx))[:, 1]))
res = {
    "fold": 1, "reference_auc": REF_AUC_FOLD1, "rerun_auc": auc, "abs_diff": abs(auc - REF_AUC_FOLD1),
    "reference_best_iteration": REF_BEST_ITER_FOLD1, "rerun_best_iteration": int(m.get_best_iteration()),  # CatBoost 원래 값(0부터 셈). analyze.py가 +1 해서 비교한다
    "rerun_best_iteration_1based": int(m.get_best_iteration()) + 1,
    "identical": bool(abs(auc - REF_AUC_FOLD1) < 1e-12 and int(m.get_best_iteration()) + 1 == REF_BEST_ITER_FOLD1),
    "train_seconds": round(time.perf_counter() - t, 1), "params": cfg.catboost.to_model_params(),
}
(out / "determinism_fold1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res))
