"""최종 조합의 Test 예측을 같은 가중치로 평균해 제출 파일을 만든다 (Kaggle에 올리지는 않는다).

사용: python diagnosis/step5_submit.py key1 key2 ...   (key: v2, base, 또는 oof 폴더의 이름)
"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from common import BASELINE, OOF, OUT, ROOT, log, logit

sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")


def test_logit(key):
    if key in ("v2", "base"):
        folder = BASELINE if key == "base" else Path(glob.glob(str(
            ROOT / "experiments/06_feature_discovery/digit/V2/catboost_cv_*"))[-1])
        sub = pd.read_csv(folder / "submission.csv")
        assert np.array_equal(sub["id"].to_numpy(), sample["id"].to_numpy())
        return logit(sub[sub.columns[1]].to_numpy())
    return np.load(OOF / f"{key}_test.npy").astype(float)


keys = sys.argv[1:]
z = np.mean([test_logit(k) for k in keys], axis=0)
out = sample.copy()
out[out.columns[1]] = 1 / (1 + np.exp(-z))
path = OUT / ("submission_" + "_".join(keys) + ".csv")
out.to_csv(path, index=False)
log(f"제출 파일 {path.name}: {len(out):,}행, 평균 {out[out.columns[1]].mean():.4f}")
