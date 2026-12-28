"""2단계: 소득 신호의 정체. 끝자리 규칙인가, 이웃 값끼리 이어지는 촘촘한 구조인가, 값마다 따로인가. (개발 구간만 사용)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from common import auc, baseline_logit, load, log, record

X, y, fold, dev, num, cat = load()
z = baseline_logit(); p = 1 / (1 + np.exp(-z)); g, h = y - p, p * (1 - p)
inc = X["monthly_income"].to_numpy()
t = pd.DataFrame({"inc": inc, "g": g, "h": h})[dev].groupby("inc").sum()
t["e"] = t.g / t.h; t["n"] = np.bincount(inc[dev], minlength=inc.max() + 1)[t.index]


def pair_corr(a, b, w):
    """가중 상관. 잡음이 섞인 추정치끼리라 절댓값은 작게 나온다. 0과 다른지를 본다."""
    a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
    r = np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b))
    return r, r * np.sqrt((w.sum() ** 2) / (w ** 2).sum())


# 같은 값의 신뢰도: 행을 반으로 나눠 두 추정이 얼마나 맞는가 (상관의 상한)
half = np.random.default_rng(1).random(len(inc)) < 0.5
def eff(mask):
    q = pd.DataFrame({"inc": inc, "g": g, "h": h})[mask].groupby("inc").sum(); return q.g / (q.h), q.h
(a, ha), (b, hb) = eff(dev & half), eff(dev & ~half)
j = a.index.intersection(b.index); w = np.minimum(ha[j], hb[j]).to_numpy()
log(f"같은 소득 값, 반씩 나눔: 상관 {pair_corr(a[j].to_numpy(), b[j].to_numpy(), w)[0]:+.3f} (z={pair_corr(a[j].to_numpy(), b[j].to_numpy(), w)[1]:.1f})")
for name, d in [(f"소득 +{k}", k) for k in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3000)]:
    k = t.index.intersection(t.index - d); w = np.minimum(t.h[k].to_numpy(), t.h[k + d].to_numpy())
    r, s = pair_corr(t.e[k].to_numpy(), t.e[k + d].to_numpy(), w)
    log(f"{name}: 상관 {r:+.3f} (z={s:+.1f}, 쌍 {len(k)})"); record("income", name, corr=r, z=s)
o = pd.read_csv(Path(__file__).resolve().parent.parent / "data/original/files/employee_attrition_hr_2026.csv")
s = t.sort_index(); e, hh = s.e.to_numpy(), s.h.to_numpy()
for lag in (1, 2, 3, 5):
    r, q = pair_corr(e[:-lag], e[lag:], np.minimum(hh[:-lag], hh[lag:])); log(f"순서로 {lag}칸 옆 값: 상관 {r:+.3f} (z={q:+.1f})")


# Fold 밖 추정으로 평활 폭을 바꿔 가며 얻는 AUC (커널 폭 0 = 값마다 따로)
base = auc(y[dev], z[dev]); vals, code = np.unique(inc, return_inverse=True)
G = np.zeros((5, len(vals))); H = np.zeros((5, len(vals)))
np.add.at(G, (fold, code), g); np.add.at(H, (fold, code), h)
for width in (0, 0.5, 1, 2, 4, 8, 16, 32, 64):
    K = np.eye(len(vals), dtype=np.float32) if width == 0 else np.exp(-0.5 * ((vals[:, None] - vals[None]) / width) ** 2).astype(np.float32)
    best = -1
    for lam in (10, 40, 150):
        adj = np.zeros(len(y))
        for k in range(5):
            Go, Ho = G.sum(0) - G[k], H.sum(0) - H[k]
            adj[fold == k] = ((K @ Go) / (K @ Ho + lam))[code[fold == k]]
        best = max(best, auc(y[dev], (z + adj)[dev]) - base)
    log(f"이웃 폭 {width:>4}: 기준 위 AUC {best:+.6f}"); record("income_width", str(width), delta=best)
