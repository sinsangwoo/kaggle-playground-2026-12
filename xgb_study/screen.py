"""합성 과정 역추적 가설의 간이 검사 (개발 구간만 사용).

방법: 기준 CatBoost의 OOF 예측이 남긴 오차를 키 값마다 다른 Fold에서 모아 보정값을 만들고, 그 Fold의 AUC가 얼마나 오르는지 본다.
대조: 같은 키의 값 번호는 그대로 두고 행만 섞은 키로 20번 반복한다. 우연히 나오는 이득의 크기다.
사용: python xgb_study/screen.py R1 R2 ...
"""
import sys

import study
from study import ORIG, auc, codes, encode_effect, hypothesis, load, load_oof, log, np, pd, record

X, y, fold, dev, num, cat = load()
D = np.flatnonzero(dev)                      # 개발 구간 행만 남긴다. 30% 구간은 이 파일에서 쓰지 않는다
X, y, fold = X.iloc[D].reset_index(drop=True), y[D], fold[D]
LAMS = (15.0, 60.0, 250.0, 1000.0)
inc = X["monthly_income"].to_numpy()
BASES = {k: load_oof(k)[D] for k in ("base", "v2")}
BASE_AUC = {k: auc(y, z) for k, z in BASES.items()}


def adjust(key, z, lam):
    p = 1 / (1 + np.exp(-z))
    g, h, out = y - p, p * (1 - p), np.zeros(len(y))
    for k in range(5):
        tr, va = fold != k, fold == k
        out[va] = encode_effect(key[tr], g[tr], h[tr], key[va], lam)
    return out


def best(key, base="base", z=None, ref=None):
    """(가장 큰 이득, 그때의 lam). lam을 고르는 낙관은 대조에도 똑같이 들어간다."""
    z = BASES[base] if z is None else z
    ref = auc(y, z) if ref is None else ref
    return max((auc(y, z + adjust(key, z, lam)) - ref, lam) for lam in LAMS)


def chain(steps, base="base"):
    """여러 키를 차례로 더한 뒤의 AUC 이득. 학습 Fold 안에서만 차례로 맞추고 검증 Fold에는 적용만 한다.

    adjust()의 결과 위에 다시 adjust()를 쌓으면 검증 Fold의 라벨이 뒤 단계의 오차에 반대 방향으로 섞여
    이득이 실제보다 낮게 나온다(2026-12-29에 대조가 -0.0068로 나와 발견). steps: [(키, lam), ...]
    """
    out = np.empty(len(y))
    for k in range(5):
        tr, va = fold != k, fold == k
        zt, zv, yt = BASES[base][tr].copy(), BASES[base][va].copy(), y[tr]
        for key, lam in steps:
            p = 1 / (1 + np.exp(-zt))
            a, size = key[tr], key.max() + 1
            e = np.bincount(a, yt - p, size) / (np.bincount(a, p * (1 - p), size) + lam)
            zt += e[a]
            zv += e[key[va]]
        out[va] = zv
    return auc(y, out) - BASE_AUC[base]


def null_max(key, base="base", times=20, seed=0):
    rng = np.random.default_rng(seed)
    return max(best(rng.permutation(key), base)[0] for _ in range(times))


def test(name, key, hid, nulls=20):
    g, lam = best(key)
    g2, _ = best(key, "v2")
    n = null_max(key, times=nulls) if nulls else None
    log(f"[{hid}] {name}: 기준 위 {g:+.6f} (lam {lam:.0f}), V2 위 {g2:+.6f}, 대조 최댓값 {n if n is None else format(n, '+.6f')}, 값 {key.max() + 1:,}개")
    record("screen", name, gain=g, over_v2=g2, null_max=n, h=hid)
    return g, g2, n


def R1():
    cuts = {"정확한 값": inc, "//10 (끝 한 자리 버림)": inc // 10, "//100": inc // 100, "%10": inc % 10, "%100": inc % 100,
            "%1000 (끝 세 자리)": inc % 1000, "%1000 // 10 (가운데 두 자리)": inc % 1000 // 10, "%2000": inc % 2000, "%3000": inc % 3000, "%5000": inc % 5000}
    got = {n: test("소득 " + n, codes(k), "R1", 8) for n, k in cuts.items()}
    return R1b()


def R1b():
    a, b = codes(inc % 1000), codes(inc)
    one = max((chain([(a, l)]), l) for l in LAMS)
    two = max((chain([(b, l)]), l) for l in LAMS)
    ab = max(chain([(a, one[1]), (b, l)]) for l in LAMS)
    ba = max(chain([(b, two[1]), (a, l)]) for l in LAMS)
    log(f"[R1] (정정) 끝 세 자리만 {one[0]:+.6f}, 정확한 값만 {two[0]:+.6f}, 끝 세 자리→정확한 값 {ab:+.6f}, 정확한 값→끝 세 자리 {ba:+.6f}")
    record("screen", "소득 끝 세 자리와 정확한 값을 차례로", gain=max(ab, ba), over_v2=None, null_max=None, h="R1")


def R7():
    """끝 세 자리가 정말 토큰인가: 자기와 정확히 같은 소득 값은 빼고, 끝 세 자리만 같은 다른 값들로 보정한다."""
    z = BASES["base"]
    p = 1 / (1 + np.exp(-z))
    g, h = y - p, p * (1 - p)
    suf, val = codes(inc % 1000), codes(inc)

    def gain(s, lam):
        out = np.zeros(len(y))
        for k in range(5):
            tr, va = fold != k, fold == k
            f = lambda key, w: np.bincount(key[tr], w[tr], key.max() + 1)[key[va]]
            out[va] = (f(s, g) - f(val, g)) / (f(s, h) - f(val, h) + lam)
        return auc(y, z + out) - BASE_AUC["base"]
    got = max(gain(suf, lam) for lam in LAMS)
    # 대조: 소득 값마다 끝 세 자리를 무작위로 다시 배정한다
    rng = np.random.default_rng(0)
    m = pd.Series(suf).groupby(val).first().to_numpy()
    n = max(max(gain(rng.permutation(m)[val], lam) for lam in LAMS) for _ in range(20))
    log(f"[R7] 끝 세 자리만 같은 다른 소득 값으로 만든 보정: 기준 위 {got:+.6f}, 대조 최댓값 {n:+.6f}")
    record("screen", "끝 세 자리만 같은 '다른' 소득 값", gain=got, over_v2=None, null_max=n, h="R7")


def R2():
    """나머지 숫자 열의 정확한 값 효과를 한 번에: 열마다 보정을 차례로 더한다 (두 바퀴)."""
    cols = [c for c in num if c != "monthly_income"]
    keys = [codes(X[c].to_numpy()) for c in cols]

    def joint(ks, base):
        return max(chain([(k, lam) for k in ks], base) for lam in (400.0, 1600.0, 6400.0))
    g, g2 = joint(keys, "base"), joint(keys, "v2")
    rng = np.random.default_rng(0)
    n = max(joint([rng.permutation(k) for k in keys], "base") for _ in range(3))
    log(f"[R2] 숫자 열 {len(cols)}개의 값 효과 한꺼번에: 기준 위 {g:+.6f}, V2 위 {g2:+.6f}, 대조 최댓값 {n:+.6f}")
    record("screen", f"나머지 숫자 열 {len(cols)}개의 정확한 값 (합쳐서)", gain=g, over_v2=g2, null_max=n, h="R2")


def R3(which="value"):
    """소득 키의 효과를 먼저 넣은 뒤, 짝으로 나눴을 때 더 오르는지."""
    label, k = ("정확한 값", inc) if which == "value" else ("끝 세 자리", inc % 1000)
    kc = codes(k)
    ref, l0 = max((chain([(kc, l)]), l) for l in LAMS)
    pair = lambda v: max(chain([(kc, l0), (codes(k, v), l)]) for l in (60.0, 250.0)) - ref
    rows = sorted(((pair(X[c].to_numpy()), c) for c in num + cat if c != "monthly_income"), reverse=True)
    rng = np.random.default_rng(1)
    n = max(pair(rng.permutation(X[c].to_numpy())) for c in ("job_role", "job_level", "department", "age", "work_mode", "burnout_score"))
    log(f"[R3] 소득 {label} x 다른 열, 소득 효과를 뺀 뒤의 이득 상위: " + ", ".join(f"{c} {g:+.6f}" for g, c in rows[:6]) + f" / 대조 {n:+.6f}")
    for g, c in rows[:4]:
        record("screen", f"소득 {label} x {c} (소득 효과를 뺀 뒤)", gain=g, over_v2=None, null_max=n, h="R3")


def R4():
    """소득 값별 다른 열의 치우침(소득의 매끄러운 추세를 뺀 평균)으로 퇴사 효과를 예측."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict
    z = BASES["base"]
    p = 1 / (1 + np.exp(-z))
    Z = pd.get_dummies(X.drop(columns="monthly_income"), columns=[c for c in cat], dtype=float).to_numpy(np.float32)
    Z = (Z - Z.mean(0)) / Z.std(0)
    for label, k in (("정확한 값", inc), ("끝 세 자리", inc % 1000)):
        kc = codes(k)
        n = np.bincount(kc)
        trend = codes(inc // 50)              # 소득 50 단위 평균을 빼서 소득 크기의 영향을 없앤다
        tn = np.bincount(trend)
        prof = np.empty((len(n), Z.shape[1]))
        for j in range(Z.shape[1]):
            r = Z[:, j] - (np.bincount(trend, Z[:, j]) / tn)[trend]
            prof[:, j] = np.bincount(kc, r) / np.sqrt(n)      # 표준화된 치우침
        e = np.bincount(kc, y - p) / np.sqrt(np.bincount(kc, p * (1 - p)))
        keep = n >= 20
        spread = prof[keep].var(0).mean()
        hat = cross_val_predict(RidgeCV(np.logspace(1, 6, 11)), prof[keep], e[keep], cv=10)
        r = np.corrcoef(hat, e[keep])[0, 1]
        rng = np.random.default_rng(0)
        nul = np.array([np.corrcoef(cross_val_predict(RidgeCV(np.logspace(1, 6, 11)), prof[keep], q := rng.permutation(e[keep]), cv=10), q)[0, 1] for _ in range(20)])
        # 치우침이 순수한 우연이면 표준화 분산은 약 1이다
        log(f"[R4] 소득 {label}: 다른 열의 치우침 분산 {spread:.3f} (우연이면 1 이하), 퇴사 효과 분산 {e[keep].var():.3f}, 예측 상관 {r:+.3f} (대조 {nul.mean():+.3f} ± {nul.std():.3f})")
        record("note", f"R4 {label}", spread=float(spread), effect_var=float(e[keep].var()), corr=float(r), null_sd=float(nul.std()))


def profiles(kind):
    """소득 키마다 다른 열이 소득 추세에서 얼마나 벗어나는지. 라벨은 쓰지 않으므로 학습 전체 행과 test를 함께 쓴다."""
    full, _, _, _, _, _ = load()
    test = pd.read_csv(study.ROOT / "data" / "test.csv")[list(full.columns)]
    test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(str)
    U = pd.concat([full, test], ignore_index=True)
    ui = U["monthly_income"].to_numpy()
    k = ui if kind == "value" else ui % 1000
    Z = pd.get_dummies(U.drop(columns="monthly_income"), columns=list(cat), dtype=np.float32)
    names, Z = list(Z.columns), Z.to_numpy(np.float32)
    Z = (Z - Z.mean(0)) / Z.std(0)
    size = k.max() + 1
    n, trend = np.bincount(k, minlength=size), codes(ui // 50)
    tn = np.bincount(trend)
    P = np.empty((size, Z.shape[1]))
    for j in range(Z.shape[1]):
        r = Z[:, j] - (np.bincount(trend, Z[:, j]) / tn)[trend]
        P[:, j] = np.bincount(k, r, size) / (n + 30.0)
    return P, n, names


def R8():
    """치우침 모양으로 예측한 효과를 소득 값 보정의 출발점으로 쓴다: e = (G + lam*mu) / (H + lam)."""
    z = BASES["base"]
    p = 1 / (1 + np.exp(-z))
    g, h = y - p, p * (1 - p)
    for kind, key in (("value", inc), ("suffix", inc % 1000)):
        P, n, _ = profiles(kind)
        size = len(P)
        stats = [(np.bincount(key[fold != k], g[fold != k], size), np.bincount(key[fold != k], h[fold != k], size)) for k in range(5)]

        def gain(P, alpha, lam, only=False):
            out = np.zeros(len(y))
            for k, (G, H) in enumerate(stats):
                A = P.T @ (P * H[:, None]) + alpha * np.eye(P.shape[1])
                mu = P @ np.linalg.solve(A, P.T @ G)
                e = mu if only else (G + lam * mu) / (H + lam)
                out[fold == k] = e[key[fold == k]]
            return auc(y, z + out) - BASE_AUC["base"]
        grid = [(a, l) for a in (100.0, 1000.0, 10000.0) for l in (30.0, 60.0, 120.0)]
        plain = max(gain(P, 1e12, l) for l in (30.0, 60.0, 120.0))
        full = max(gain(P, a, l) for a, l in grid)
        only = max(gain(P, a, 0, True) for a in (100.0, 1000.0, 10000.0))
        rng, seen = np.random.default_rng(0), np.flatnonzero(n)
        nul = []
        for _ in range(10):
            Q = P.copy()
            Q[seen] = P[rng.permutation(seen)]
            nul.append((max(gain(Q, a, l) for a, l in grid), max(gain(Q, a, 0, True) for a in (100.0, 1000.0, 10000.0))))
        nul = np.max(nul, 0)
        name = "정확한 값" if kind == "value" else "끝 세 자리"
        log(f"[R8] 소득 {name}: 값 보정만 {plain:+.6f}, 치우침 모양만 {only:+.6f} (대조 {nul[1]:+.6f}), 둘을 합침 {full:+.6f} (대조 {nul[0]:+.6f})")
        record("screen", f"소득 {name}별 치우침 모양만", gain=only, over_v2=None, null_max=float(nul[1]), h="R8")
        record("screen", f"소득 {name}별 치우침 모양 + 값 보정", gain=full, over_v2=None, null_max=float(nul[0]), h="R8")


def R5():
    o = pd.read_csv(ORIG)
    o["uses_ai_tools_at_work"] = o["uses_ai_tools_at_work"].astype(str)
    yo = (o["attrition"] == "Yes").to_numpy(float)
    z = BASES["base"]
    p = 1 / (1 + np.exp(-z))
    g, h = y - p, p * (1 - p)
    for cols in (["job_role"], ["age"], ["job_role", "job_level"], ["job_role", "work_mode", "education_level"], ["total_working_years"], ["years_at_company"], ["burnout_score"]):
        keys = ["monthly_income"] + cols
        t = o[keys].assign(yo=yo).groupby(keys)["yo"].mean()
        lab = pd.MultiIndex.from_frame(X[keys]).map(t.to_dict()) if len(keys) > 1 else X[keys[0]].map(t)
        lab = np.asarray(lab, float)
        hit = ~np.isnan(lab)
        e1, e0 = [g[m].sum() / h[m].sum() for m in (hit & (lab > 0.5), hit & (lab <= 0.5))]
        se = np.sqrt(1 / h[hit & (lab > 0.5)].sum() + 1 / h[hit & (lab <= 0.5)].sum())
        key = np.where(hit, np.where(lab > 0.5, 2, 1), 0)
        gain = best(key)[0]
        log(f"[R5] 원본과 (소득+{'+'.join(cols)}) 일치 {hit.mean():.2%}: 원본이 퇴사일 때와 아닐 때의 오차 차이 {e1 - e0:+.3f} (z={(e1 - e0) / se:+.1f}), 이득 {gain:+.6f}")
        record("screen", f"원본과 소득+{'+'.join(cols)} 일치 → 원본 라벨", gain=gain, over_v2=None, null_max=None, h="R5", z=float((e1 - e0) / se), hit=float(hit.mean()))


def R6():
    import lightgbm as lgb
    o = pd.read_csv(ORIG)[list(X.columns)]
    o["uses_ai_tools_at_work"] = o["uses_ai_tools_at_work"].astype(str)
    A = pd.concat([X, o], ignore_index=True)
    for c in cat:
        A[c] = A[c].astype("category")
    lab = np.r_[np.zeros(len(X)), np.ones(len(o))]
    part = np.random.default_rng(0).integers(0, 5, len(A))
    s = np.zeros(len(A))
    for k in range(5):
        tr = part != k
        w = np.where(lab == 1, (lab[tr] == 0).sum() / (lab[tr] == 1).sum(), 1.0)
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.7, num_threads=4, verbose=-1, seed=0),
                      lgb.Dataset(A[tr], lab[tr], weight=w[tr]), 200)
        s[~tr] = m.predict(A[~tr], raw_score=True)
    d = auc(lab, s)
    score = s[:len(X)]
    q = np.searchsorted(np.quantile(score, np.linspace(0, 1, 51)[1:-1]), score)
    log(f"[R6] 원본과 합성 구별 AUC {d:.4f}")
    test(f"원본 같은 정도 (구별 AUC {d:.3f}), 50구간", q, "R6")
    zq = np.searchsorted(np.quantile(BASES['base'], np.linspace(0, 1, 11)[1:-1]), BASES['base'])
    test("원본 같은 정도 x 기준 예측 구간", codes(q, zq), "R6")


def R3s():
    R3("suffix")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        hypothesis(name[:2], status="시험 중")
        globals()[name]()
