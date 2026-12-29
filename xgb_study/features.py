"""Feature 구성. 타깃을 쓰는 인코딩은 모두 학습 Fold 안에서만 계산한다.

build(이름, 모델 종류, X, y, 학습 행, test, 범주형 열, 스레드) → (전체 행의 Feature, test의 Feature, 범주형 열)
"""
import numpy as np
import pandas as pd

SETS = {
    "base": {"title": "원본 27개"},
    "v2": {"title": "소득 Feature(V2)"},
    "eb": {"title": "소득 값 보정(지문 없음)"},
    "fp": {"title": "소득 지문"},
    "fpnull": {"title": "가짜 지문(섞음)"},
    "v2fp": {"title": "V2 + 소득 지문"},
}
LAM, ALPHA, SHRINK = 60.0, 300.0, 500.0      # 값 보정의 수축, 지문 회귀의 규제, 지문의 수축. 개발 구간 간이 검사로 정했다


def _fingerprint(X, test, cat, null):
    """소득 값(행 번호) x 지문. 라벨을 쓰지 않으므로 한 번만 계산해 저장해 둔다."""
    from study import OOF
    from fingerprint import fingerprint
    path = OOF / "fingerprint.npz"
    if not path.exists():
        U = pd.concat([X, test], ignore_index=True)
        S, n, _ = fingerprint(U, U["monthly_income"].to_numpy(), cat)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, S=S, n=n)
    f = np.load(path)
    S, n = f["S"].astype(float), f["n"]
    P = S / (n + SHRINK)[:, None]
    if null:                                  # 지문의 주인을 뒤섞는다: 지문의 내용이 아니라 계산 방식이 만든 이득을 재기 위해
        seen = np.flatnonzero(n)
        P[seen] = P[np.random.default_rng(0).permutation(seen)]
    return P


def _residuals(A, y, tr, tag, threads):
    """학습 Fold 안쪽 5조각으로 만든 예측이 남긴 오차 (g, h, 조각 번호)."""
    import xgboost as xgb
    from study import OOF
    path = OOF / "folds" / f"inner_{tag}.npz"
    if path.exists():
        f = np.load(path)
        if np.array_equal(f["tr"], tr):
            return f["g"], f["h"], f["part"]
    part, p = np.random.default_rng(11).integers(0, 5, len(tr)), np.empty(len(tr))
    params = dict(objective="binary:logistic", tree_method="hist", max_depth=4, eta=0.08, min_child_weight=30, subsample=0.8,
                  colsample_bytree=0.7, reg_lambda=5.0, seed=1, nthread=threads)
    for k in range(5):
        a, b = tr[part != k], tr[part == k]
        d = xgb.QuantileDMatrix(A.iloc[a], y[a], enable_categorical=True, nthread=threads)
        p[part == k] = xgb.train(params, d, 400).predict(xgb.DMatrix(A.iloc[b], enable_categorical=True, nthread=threads))
    g, h = y[tr] - p, p * (1 - p)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, tr=tr, g=g.astype(np.float32), h=h.astype(np.float32), part=part)
    return g, h, part


def income_effects(X, y, tr, test, cat, threads, mode, A):
    """소득 값마다 남은 오차를 보정값으로. fp는 지문으로 짐작한 값을 출발점으로 쓴다."""
    ia, ib = X["monthly_income"].to_numpy(), test["monthly_income"].to_numpy()
    size = max(ia.max(), ib.max()) + 1
    tag = f"{len(tr)}_{int(tr[::1000].sum())}"
    g, h, part = _residuals(A, y, tr, tag, threads)
    P = None if mode == "eb" else _fingerprint(X, test, cat, mode == "fpnull")

    def tables(m):
        G, H = np.bincount(ia[tr[m]], g[m], size), np.bincount(ia[tr[m]], h[m], size)
        mu = np.zeros(size) if P is None else P @ np.linalg.solve(P.T @ (P * H[:, None]) + ALPHA * np.eye(P.shape[1]), P.T @ G)
        return (G + LAM * mu) / (H + LAM), mu
    e, mu = tables(np.ones(len(tr), bool))
    ea, ma = e[ia], mu[ia]
    for k in range(5):
        e1, mu1 = tables(part != k)
        rows = tr[part == k]
        ea[rows], ma[rows] = e1[ia[rows]], mu1[ia[rows]]
    out = {"income_effect": (ea, e[ib])}
    if P is not None:
        out["income_fingerprint"] = (ma, mu[ib])
    return out


def target_encode(key, key_test, y, tr, lam, seed=0, parts=5):
    """값마다의 퇴사율을 수축해 숫자로 바꾼다. 학습 행은 자기 자신이 들어가지 않도록 안쪽 5조각으로 나눠 계산한다."""
    prior = y[tr].mean()
    size = int(max(key.max(), key_test.max())) + 1

    def table(rows):
        s, n = np.bincount(key[rows], y[rows], size), np.bincount(key[rows], minlength=size)
        return (s + lam * prior) / (n + lam)
    full = table(tr)
    out = full[key]
    part = np.random.default_rng(seed).integers(0, parts, len(tr))
    for p in range(parts):
        out[tr[part == p]] = table(tr[part != p])[key[tr[part == p]]]
    return out, full[key_test]


def build(name, kind, X, y, tr, test, cat, threads):
    A, B, cats = X.copy(), test.copy(), list(cat)
    if kind == "xgb":
        for c in cat:
            A[c] = A[c].astype("category")
            B[c] = pd.Categorical(B[c], categories=A[c].cat.categories)
    if name in ("eb", "fp", "fpnull", "v2fp"):
        Q = X.copy()
        for c in cat:
            Q[c] = Q[c].astype("category")
        for col, (a, b) in income_effects(X, y, tr, test, cat, threads, "fp" if name == "v2fp" else name, Q).items():
            A[col], B[col] = a, b
    if name in ("v2", "v2fp"):
        ia, ib = X["monthly_income"].to_numpy(), test["monthly_income"].to_numpy()
        for col, ka, kb in (("income_mod1000", ia % 1000, ib % 1000), ("income_value_cat", ia, ib)):
            if kind == "cat":            # CatBoost는 범주를 스스로 인코딩한다
                A[col], B[col] = ka.astype(str), kb.astype(str)
                cats.append(col)
            else:                        # XGBoost에는 그 기능이 없어 같은 정보를 퇴사율로 바꿔 준다
                A[col], B[col] = target_encode(ka, kb, y, tr, 50.0)
    return A, B, cats
