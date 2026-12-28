"""1단계: 기준 CatBoost가 잃는 점수가 '표현 방식' 때문인지 본다.

같은 27개 열, 같은 Fold로 모양이 다른 모델을 학습하고 CatBoost와 섞는다.
같은 정보를 다르게 표현한 모델과 섞어 점수가 오르면, 그만큼은 정보가 아니라 표현에서 잃은 것이다.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from common import OOF, auc, baseline_logit, load, log, record, save_oof

X, y, fold, dev, num, cat = load()
base = baseline_logit()
base_dev = auc(y[dev], base[dev])
torch.set_num_threads(6)


def linear(tr, va):
    sc, oh = StandardScaler().fit(X.loc[tr, num]), OneHotEncoder(drop="first").fit(X.loc[tr, cat])
    f = lambda i: sparse.hstack([sparse.csr_matrix(sc.transform(X.loc[i, num])), oh.transform(X.loc[i, cat])]).tocsr()
    return LogisticRegression(max_iter=500).fit(f(tr), y[tr]).decision_function(f(va))


def additive(tr, va):
    """열마다 매끄러운 곡선 하나씩을 더한 모델 (열끼리의 상호작용 없음)."""
    sc = StandardScaler().fit(X.loc[tr, num])
    sp = SplineTransformer(n_knots=10, knots="quantile", sparse_output=True).fit(sc.transform(X.loc[tr, num]))
    oh = OneHotEncoder().fit(X.loc[tr, cat])
    f = lambda i: sparse.hstack([sp.transform(sc.transform(X.loc[i, num])), oh.transform(X.loc[i, cat])]).tocsr()
    return LogisticRegression(max_iter=400, C=1.0).fit(f(tr), y[tr]).decision_function(f(va))


class Net(torch.nn.Module):
    def __init__(self, n_num, sizes, width=256, drop=0.1):
        super().__init__()
        self.emb = torch.nn.ModuleList([torch.nn.Embedding(s, 8) for s in sizes])
        d = n_num + 8 * len(sizes)
        self.skip = torch.nn.Linear(d, 1)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, width), torch.nn.SiLU(), torch.nn.Dropout(drop),
            torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Dropout(drop),
            torch.nn.Linear(width, 1))

    def forward(self, a, c):
        x = torch.cat([a] + [e(c[:, i]) for i, e in enumerate(self.emb)], 1)
        return (self.skip(x) + self.net(x)).squeeze(1)


codes = np.stack([X[c].astype("category").cat.codes.to_numpy() for c in cat], 1).astype(np.int64)
sizes = (codes.max(0) + 1).tolist()


def smooth_net(tr, va, epochs=14, seed=0):
    """매끄러운 곡면을 배우는 신경망. 검증 Fold로 멈추지 않고 반복 수를 고정한다."""
    torch.manual_seed(seed)
    sc = StandardScaler().fit(X.loc[tr, num])
    A = torch.from_numpy(sc.transform(X[num]).astype(np.float32))
    C, T = torch.from_numpy(codes), torch.from_numpy(y.astype(np.float32))
    tr, va = torch.from_numpy(np.flatnonzero(tr)), torch.from_numpy(np.flatnonzero(va))
    m, bs = Net(len(num), sizes), 2048
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(tr) // bs + 1))
    for _ in range(epochs):
        m.train()
        for i in tr[torch.randperm(len(tr))].split(bs):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(A[i], C[i]), T[i])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    with torch.no_grad():
        return torch.cat([m(A[i], C[i]) for i in va.split(20000)]).numpy()


def blend(zs):
    """개발 구간에서 로지스틱 회귀로 섞은 점수 (가중치 몇 개뿐이라 과적합 여지는 작다)."""
    Z = np.stack(zs, 1)
    w = LogisticRegression(C=1e6).fit(Z[dev], y[dev]).coef_[0]
    return auc(y[dev], Z[dev] @ w), w


log(f"개발 구간 기준 CatBoost AUC {base_dev:.6f} (행 {dev.sum():,})")
record("headroom", "CatBoost (기준)", auc=base_dev, delta=0.0, blend=None)
done = [base]
for name, title, fn in (("linear", "선형", linear), ("additive", "열별 곡선의 합", additive),
                        ("smooth_net", "매끄러운 신경망", smooth_net)):
    t = time.time()
    path = OOF / f"{name}.npy"
    if path.exists():
        z = np.load(path).astype(float)
    else:
        z = np.zeros(len(y))
        for k in range(5):
            z[fold == k] = fn(fold != k, fold == k)
            log(f"{title} Fold {k + 1}/5 AUC {auc(y[fold == k], z[fold == k]):.6f} (기준 {auc(y[fold == k], base[fold == k]):.6f})")
        save_oof(name, z)
    a, (b, w) = auc(y[dev], z[dev]), blend([base, z])
    done.append(z)
    log(f"{title}: 단독 {a:.6f} ({a - base_dev:+.6f}), CatBoost와 섞으면 {b:.6f} ({b - base_dev:+.6f}), 가중치 {w.round(2)}, {time.time() - t:.0f}초")
    record("headroom", title, auc=a, delta=a - base_dev, blend=b - base_dev)
b, w = blend(done)
log(f"네 모델 모두 섞음 {b:.6f} ({b - base_dev:+.6f}), 가중치 {w.round(2)}")
record("headroom", "모두 섞음", auc=b, delta=b - base_dev, blend=b - base_dev)
