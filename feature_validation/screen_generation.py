"""가설 목록에서 status가 '간이 검사 대기'인 항목을 몇 초짜리 잔차 검사로 먼저 거른다.

검사: 값을 구간으로 나누고, Fold 밖의 행에서 구한 잔차 보정값을 기준 OOF logit에 더했을 때의 AUC 변화.
양성 대조(income_mod1000)를 같이 재서 검사가 신호를 잡는지 확인한다.
PROMOTE 이상이면 '대기'로 올려 recursive.py가 평가표 항목(C1·C2)을 재게 한다.

사용: python feature_validation/screen_generation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import analyze  # noqa: E402
import recursive  # noqa: E402
from catboost_pipeline.features import ORIG_PATH  # noqa: E402

ROOT = recursive.ROOT
PROMOTE = 0.00003


def load():
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "test.csv")
    full = pd.concat([tr.drop(columns="attrition"), te], ignore_index=True)
    base = pd.read_csv(analyze.DEFAULT_BASELINE / "oof_predictions.csv")
    assert np.array_equal(base["id"].to_numpy(), tr["id"].to_numpy())
    p = base["pred"].clip(1e-7, 1 - 1e-7).to_numpy()
    return full, len(tr), base["y_true"].to_numpy(float), base["fold"].to_numpy() - 1, p


class Screen:
    def __init__(self, y, fold, p):
        self.y, self.fold = y, fold
        self.z = np.log(p / (1 - p))
        self.g, self.h = y - p, p * (1 - p)
        self.base = self.auc(self.z)
        self.base_ll = self.ll(self.z)

    def auc(self, s):
        r = rankdata(s)
        n1 = self.y.sum()
        return (r[self.y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(self.y) - n1))

    def ll(self, s):
        return np.mean(np.logaddexp(0, s) - self.y * s)

    def gain(self, code: np.ndarray) -> float:
        m = int(code.max()) + 1
        G, H = np.zeros((5, m)), np.zeros((5, m))
        np.add.at(G, (self.fold, code), self.g)
        np.add.at(H, (self.fold, code), self.h)
        best = 0.0, 0.0
        for lam in (20.0, 200.0):
            adj = ((G.sum(0)[None, :] - G) / (H.sum(0)[None, :] - H + lam))[self.fold, code]
            d = self.ll(self.z + adj) - self.base_ll
            if d < best[0]:
                best = d, self.auc(self.z + adj) - self.base
        return best[1] if best[0] < -2e-6 else 0.0

    def value(self, values: np.ndarray) -> float:
        """연속값은 분위수 구간(50, 500)으로, 값의 종류가 적으면 그대로 검사해 큰 쪽을 돌려준다."""
        if pd.Series(values).nunique() <= 1000:
            return self.gain(pd.factorize(values)[0])
        out = []
        for q in (50, 500):
            edges = np.unique(np.quantile(values, np.linspace(0, 1, q + 1)[1:-1]))
            out.append(self.gain(np.searchsorted(edges, values, side="right")))
        return max(out)


# ---------------------------------------------------------------- 2세대 후보 값

def others_mean(full: pd.DataFrame, key: pd.Series, column: str) -> np.ndarray:
    """같은 key를 가진 다른 행들(train+test, 타깃 미사용)의 평균. 혼자면 전체 평균."""
    g = full.groupby(key)[column]
    total, size = g.transform("sum"), g.transform("size")
    mean = (total - full[column]) / (size - 1).replace(0, np.nan)
    return mean.fillna(full[column].mean()).to_numpy()


def original_table():
    o = pd.read_csv(ORIG_PATH)
    return o.drop(columns=["employee_id", "attrition"])


def distance_to_original(full: pd.DataFrame, n: int) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors
    o = original_table()
    cats = [c for c in o.columns if o[c].dtype.kind not in "if"]
    nums = [c for c in o.columns if c not in cats]
    mean, std = o[nums].mean(), o[nums].std()
    both = pd.concat([o, full.iloc[:n][o.columns]], ignore_index=True)
    X = [((both[nums] - mean) / std).to_numpy(np.float32)]
    for c in cats:
        X.append(pd.get_dummies(both[c].astype(str)).to_numpy(np.float32) * np.float32(0.7071))
    X = np.hstack(X)
    nn = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=4).fit(X[:len(o)])
    out = [nn.kneighbors(X[len(o) + i:len(o) + i + 50000])[0][:, 0] for i in range(0, n, 50000)]
    return np.concatenate(out)


def unseen_count(full: pd.DataFrame) -> np.ndarray:
    o = original_table()
    total = np.zeros(len(full))
    for c in o.columns:
        if o[c].dtype.kind in "if":
            total += ~full[c].isin(set(o[c])).to_numpy()
    return total


# ---------------------------------------------------------------- 3세대 후보 값
_neighbor_cache: dict = {}
KNN_COLUMNS = ["engagement_score", "burnout_score", "manager_support_score", "work_life_balance_score",
               "overtime_hours_per_week", "monthly_income", "job_level", "years_since_promotion"]


def labels_and_folds(n: int):
    base = pd.read_csv(analyze.DEFAULT_BASELINE / "oof_predictions.csv")
    return base["y_true"].to_numpy(float), base["fold"].to_numpy() - 1


def id_neighbors_label_rate(full: pd.DataFrame, n: int, radius: int = 50) -> np.ndarray:
    """번호가 앞뒤 radius 안인 행 가운데 자기 Fold가 아닌 행의 퇴사 비율."""
    y, fold = labels_and_folds(n)
    out = np.full(len(full), y.mean())
    for k in range(5):
        known = (fold != k).astype(float)
        cy = np.concatenate([[0], np.cumsum(y * known)])
        cn = np.concatenate([[0], np.cumsum(known)])
        i = np.flatnonzero(fold == k)
        lo, hi = np.maximum(i - radius, 0), np.minimum(i + radius + 1, n)
        out[i] = (cy[hi] - cy[lo]) / np.maximum(cn[hi] - cn[lo], 1)
    return out


def neighbors(full: pd.DataFrame, n: int, k: int = 100):
    if (n, k) in _neighbor_cache:
        return _neighbor_cache[(n, k)]
    """자기 Fold가 아닌 행 가운데 가장 닮은 k개의 (퇴사 비율, k번째 거리)."""
    from sklearn.neighbors import NearestNeighbors
    y, fold = labels_and_folds(n)
    X = full.iloc[:n][KNN_COLUMNS]
    X = ((X - X.mean()) / X.std()).to_numpy(np.float32)
    rate, dist = np.zeros(n), np.zeros(n)
    for f in range(5):
        va, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        nn = NearestNeighbors(n_neighbors=k, algorithm="kd_tree", n_jobs=4).fit(X[tr])
        d, j = nn.kneighbors(X[va])
        rate[va], dist[va] = y[tr][j].mean(axis=1), d[:, -1]
        recursive.log(f"닮은 행 찾기 Fold {f + 1}/5 완료")
    _neighbor_cache[(n, k)] = rate, dist
    return rate, dist


def income_vs_peers(full: pd.DataFrame) -> np.ndarray:
    peer = full.groupby(["job_role", "job_level"])["monthly_income"].transform("median")
    return (full["monthly_income"] / peer).to_numpy()


def builders(full: pd.DataFrame, n: int) -> dict:
    inc = full["monthly_income"]
    mod = inc % 1000
    out = {
        "id_block_2000": lambda: (full["id"] // 2000).to_numpy(),
        "id_mod_1000": lambda: (full["id"] % 1000).to_numpy(),
        "dist_to_original": lambda: distance_to_original(full, n),
        "n_values_unseen_in_original": lambda: unseen_count(full),
        "income_digit_matches_score_decimals": lambda: sum(
            ((np.round(full[c] * 10).astype(int) % 10) == (inc % 10)).astype(int)
            for c in ("manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score")
        ).to_numpy(),
        "id_neighbors_label_rate": lambda: id_neighbors_label_rate(full, n),
        "similar_rows_label_rate": lambda: neighbors(full, n)[0],
        "distance_to_100th_neighbor": lambda: neighbors(full, n)[1],
        "income_vs_role_level_peers": lambda: income_vs_peers(full),
    }
    for col in ("burnout_score", "engagement_score", "manager_support_score", "overtime_hours_per_week"):
        out[f"same_income_others_{col}"] = lambda col=col: others_mean(full, inc, col)
        out[f"same_digits_others_{col}"] = lambda col=col: others_mean(full, mod, col)
    return out


def main() -> None:
    full, n, y, fold, p = load()
    screen = Screen(y, fold, p)
    control = screen.value((full["monthly_income"] % 1000).to_numpy()[:n])
    recursive.log(f"간이 검사 양성 대조 income_mod1000: {control:+.6f}")
    assert control > 0.0002, "양성 대조가 잡히지 않아 검사를 믿을 수 없습니다."
    make = builders(full, n)
    for h in [r for r in recursive.load() if r["status"] == "간이 검사 대기"]:
        recursive.update(h["id"], status="간이 검사 중")
        values = np.asarray(make[h["feature"]]())[:n]
        gain = screen.value(values)
        if gain >= PROMOTE:
            recursive.update(h["id"], status="대기", screen_delta=gain)
        else:
            recursive.update(h["id"], status="간이 검사에서 기각", screen_delta=gain, result="기각",
                             learned=f"간이 검사 AUC 변화 {gain:+.6f}. 기준 {PROMOTE:.5f}에 못 미쳐 평가표 항목을 재지 않았다.")
        recursive.log(f"{h['id']} {h['feature']}: 간이 검사 {gain:+.6f}")
    recursive.log("[간이 검사 끝]")


if __name__ == "__main__":
    main()
