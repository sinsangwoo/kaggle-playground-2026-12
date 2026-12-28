"""저장된 운영 설정 실행의 OOF를 logit으로 읽는다."""
import glob

import pandas as pd

from common import ROOT, logit


def production(run):
    path = glob.glob(str(ROOT / "experiments/06_feature_discovery/digit" / run / "catboost_cv_*/oof_predictions.csv"))[-1]
    return logit(pd.read_csv(path)["pred"].to_numpy())
