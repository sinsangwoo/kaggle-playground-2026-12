"""소득 값의 '지문': 같은 소득 값을 가진 행들에서 다른 열의 분포가 소득 추세와 얼마나 다른가.

생성기가 소득 값마다 고유한 벡터 w_v를 두었다면, 그 벡터는 퇴사뿐 아니라 다른 모든 열도 함께 민다.
퇴사 라벨은 잡음이 크지만 다른 열은 라벨 없이 잴 수 있으므로, 학습과 test 100만 행으로 w_v를 추정한다.
라벨을 쓰지 않으므로 Fold마다 다시 계산할 필요가 없다.
"""
import numpy as np
import pandas as pd


def basis(U, cat, bins=6):
    """다른 열을 구간·범주 표시로 펼친다(평균만이 아니라 분포의 모양까지 보기 위해)."""
    parts, names = [], []
    for c in U.columns:
        if c == "monthly_income":
            continue
        if c in cat:
            code, lab = pd.factorize(U[c], sort=True)
        else:
            v = U[c].to_numpy(float)
            code = np.searchsorted(np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1])), v, side="left")
            lab = range(code.max() + 1)
        for i, l in enumerate(lab):
            m = code == i
            if m.mean() > 0.002:
                parts.append(m)
                names.append(f"{c}={l}")
    return parts, names


def fingerprint(U, key, cat, trend_width=50, bins=6):
    """(값 x 열) 표준화 치우침 합계 S와 행 수 n. 우연뿐이면 S의 각 칸은 분산이 약 n이다."""
    inc = U["monthly_income"].to_numpy()
    trend = pd.factorize(inc // trend_width)[0]
    tn, size = np.bincount(trend), key.max() + 1
    parts, names = basis(U, cat, bins)
    S = np.empty((size, len(parts)), np.float32)
    for j, m in enumerate(parts):
        mu = (np.bincount(trend, m) / tn)[trend]
        S[:, j] = np.bincount(key, (m - mu) / np.sqrt(m.mean() * (1 - m.mean())), size)
    return S, np.bincount(key, minlength=size), names


def embed(S, n, k, shrink=30.0):
    """지문의 주성분 k개. 행이 적은 값은 0 쪽으로 당긴다."""
    seen = n > 0
    W = S[seen] / np.sqrt(n[seen])[:, None]            # 우연뿐이면 분산 1
    _, s, V = np.linalg.svd(W - 0, full_matrices=False)
    return (S / (n + shrink)[:, None]) @ V[:k].T, s ** 2 / seen.sum(), V[:k]
