"""채택한 Feature '소득 토큰 보정': 소득 값마다 남은 오차를 모아 모델의 예측(logit)에 더한다.

보정값 e_v = (G_v + LAM * m_v) / (H_v + LAM)
  G, H : 학습 Fold에서 소득 값 v인 행들의 남은 오차 합과 무게 (학습 Fold 안쪽 5조각 예측으로 잰다)
  m_v  : 출발점 = 끝 세 자리가 같은 '다른' 소득 값들의 효과 + 지문(라벨 없이 잰 다른 열의 치우침)으로 짐작한 효과
검증 Fold와 test에는 적용만 한다. 설정은 2026-12-29 역추적 단계에서 개발 구간으로 고정했다.

사용: python xgb_study/offset.py validate          가짜 대조 10개씩과 비교
      python xgb_study/offset.py build [2027]      보정값 저장 (oof/offset_token[@2027].npy, _test.npy)
"""
import sys

import features as F
import study
from study import OOF, ROOT, auc, load, load_oof, log, np, pd, record, save_oof

LAM, ALPHA, SHRINK, KS = 60.0, 100.0, 500.0, 300.0
MODELS = {"xgb_d3__base": "XGBoost 깊이 3", "cat_d3": "CatBoost 깊이 3", "lgb7": "LightGBM 잎 7"}


def effect(G, H, P, suffix, parts=("suffix", "finger")):
    m, G1, n = np.zeros(len(G)), G, suffix.max() + 1
    if "suffix" in parts:
        m = (np.bincount(suffix, G, n)[suffix] - G) / (np.bincount(suffix, H, n)[suffix] - H + KS)
        G1 = G - H * m
    if "finger" in parts:
        m = m + P @ np.linalg.solve(P.T @ (P * H[:, None]) + ALPHA * np.eye(P.shape[1]), P.T @ G1)
    return (G + LAM * m) / (H + LAM)


def prepare(fold=None, threads=8):
    X, y, base_fold, dev, num, cat = load()
    fold = base_fold if fold is None else fold
    test = pd.read_csv(ROOT / "data" / "test.csv")[list(X.columns)]
    test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(str)
    ia, ib = X["monthly_income"].to_numpy(), test["monthly_income"].to_numpy()
    size = max(ia.max(), ib.max()) + 1
    F._fingerprint(X, test, cat, False)
    f = np.load(OOF / "fingerprint.npz")
    P, seen = f["S"].astype(float) / (f["n"] + SHRINK)[:, None], np.flatnonzero(f["n"])
    Q = X.copy()
    for c in cat:
        Q[c] = Q[c].astype("category")
    GH = []
    for k in range(5):
        tr = np.flatnonzero(fold != k)
        g, h, _ = F._residuals(Q, y, tr, f"{len(tr)}_{int(tr[::1000].sum())}", threads)
        GH.append((np.bincount(ia[tr], g, size), np.bincount(ia[tr], h, size)))
    return dict(y=y, fold=fold, dev=dev, ia=ia, ib=ib, P=P, seen=seen, GH=GH, suffix=np.arange(size) % 1000)


def apply(d, P=None, suffix=None, parts=("suffix", "finger")):
    out, t = np.zeros(len(d["y"])), np.zeros(len(d["ib"]))
    for k, (G, H) in enumerate(d["GH"]):
        e = effect(G, H, d["P"] if P is None else P, d["suffix"] if suffix is None else suffix, parts)
        va = d["fold"] == k
        out[va] = e[d["ia"][va]]
        t += e[d["ib"]] / 5
    return out, t


def validate():
    d = prepare()
    y, fold, dev = d["y"], d["fold"], d["dev"]
    Z = {m: load_oof(m) for m in MODELS}
    ref = {m: auc(y[dev], z[dev]) for m, z in Z.items()}
    gain = lambda o: np.array([auc(y[dev], (Z[m] + o)[dev]) - ref[m] for m in MODELS])
    rng = np.random.default_rng(3)

    def shuffled(what):
        P, s = d["P"], d["suffix"]
        if what == "finger":
            P = P.copy()
            P[d["seen"]] = d["P"][rng.permutation(d["seen"])]
        if what == "suffix":
            s = s.copy()
            s[d["seen"]] = d["suffix"][rng.permutation(d["seen"])]
        return gain(apply(d, P, s)[0])
    full = apply(d)[0]
    rows = {"값 보정만": gain(apply(d, parts=())[0]), "값 + 끝 세 자리": gain(apply(d, parts=("suffix",))[0]), "값 + 지문": gain(apply(d, parts=("finger",))[0]),
            "값 + 끝 세 자리 + 지문 (채택안)": gain(full)}
    null = {w: np.array([shuffled(w) for _ in range(10)]) for w in ("suffix", "finger")}
    for n, g in rows.items():
        record("validation", n, h="R10", gain=float(g.mean()), by={MODELS[m]: float(v) for m, v in zip(MODELS, g)})
        log(f"[검증] {n}: " + ", ".join(f"{MODELS[m]} {v * 1e4:+.2f}점" for m, v in zip(MODELS, g)))
    for w, t in (("suffix", "끝 세 자리를 섞은 대조 (10개 중 최대)"), ("finger", "지문을 섞은 대조 (10개 중 최대)")):
        g = null[w].mean(1).max()
        record("validation", t, h="R10", gain=float(g), by={}, control=True)
        log(f"[검증] {t}: {g * 1e4:+.2f}점 (평균 {null[w].mean() * 1e4:+.2f}점)")
    for m, z in Z.items():
        up = [(auc(y[fold == k], (z + full)[fold == k]) - auc(y[fold == k], z[fold == k])) * 1e4 for k in range(5)]
        log(f"[검증] 채택안을 {MODELS[m]}에 더함, Fold별 {np.round(up, 1).tolist()}")


def build(seed=None):
    fold = None
    if seed:
        from sklearn.model_selection import StratifiedKFold
        X, y, *_ = load()
        fold = np.empty(len(y), int)
        for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=int(seed)).split(X, y)):
            fold[v] = k
    d = prepare(fold)
    o, t = apply(d)
    tag = f"@{seed}" if seed else ""
    save_oof(f"offset_token{tag}", o)
    save_oof(f"offset_token{tag}_test", t)
    if seed:
        z, y = load_oof(f"xgb_d3__base@{seed}"), d["y"]
        up = [(auc(y[fold == k], (z + o)[fold == k]) - auc(y[fold == k], z[fold == k])) * 1e4 for k in range(5)]
        g = auc(y, z + o) - auc(y, z)
        record("validation", f"분할 seed {seed}로 다시 학습한 XGBoost에 채택안", h="R10", gain=g, by={}, folds=up)
        log(f"[검증] 분할 {seed}: 채택안 {g * 1e4:+.2f}점, Fold별 {np.round(up, 1).tolist()}")


if __name__ == "__main__":
    {"validate": validate, "build": build}[sys.argv[1]](*sys.argv[2:])
