"""4단계: 진단에서 나온 조합을 저장된 OOF로 비교한다 (개발 구간만, 가중치는 모두 같게 고정)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from common import OOF, auc, baseline_logit, load, log, record
from step4_combine_lib import production

X, y, fold, dev, num, cat = load()


models = {"CatBoost 기준": baseline_logit(), "CatBoost+소득 Feature(V2)": production("V2")}
for key, title in (("lgb7", "LightGBM 잎 7"), ("lgb31", "LightGBM 잎 31"), ("cat_d3", "CatBoost 깊이 3"),
                   ("cat_d3_income", "CatBoost 깊이 3+소득"), ("additive", "곡선 합")):
    if (OOF / f"{key}.npy").exists():
        models[title] = np.load(OOF / f"{key}.npy").astype(float)

base = auc(y[dev], models["CatBoost 기준"][dev])
combos = [["CatBoost+소득 Feature(V2)"], ["CatBoost 기준", "LightGBM 잎 7"], ["CatBoost+소득 Feature(V2)", "LightGBM 잎 7"],
          ["CatBoost+소득 Feature(V2)", "LightGBM 잎 7", "LightGBM 잎 31"],
          ["CatBoost 깊이 3+소득", "LightGBM 잎 7"], ["CatBoost+소득 Feature(V2)", "CatBoost 깊이 3+소득", "LightGBM 잎 7"],
          ["CatBoost+소득 Feature(V2)", "CatBoost 깊이 3"], ["CatBoost+소득 Feature(V2)", "LightGBM 잎 7", "CatBoost 깊이 3"],
          ["CatBoost+소득 Feature(V2)", "CatBoost 깊이 3+소득"]]
for c in combos:
    if all(m in models for m in c):
        z = np.mean([models[m] for m in c], axis=0)
        d = auc(y[dev], z[dev]) - base
        folds = sum(auc(y[dev & (fold == k)], z[dev & (fold == k)]) > auc(y[dev & (fold == k)], models["CatBoost 기준"][dev & (fold == k)])
                    for k in range(5))
        name = " + ".join(c)
        log(f"조합 {name}: {d:+.6f}, 오른 Fold {folds}/5")
        record("design", name, delta=d, note=f"오른 Fold {folds}/5")
