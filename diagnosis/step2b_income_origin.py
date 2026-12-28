"""소득 값별 효과가 원본의 같은 소득 행에서 왔는지: 원본 라벨·위험·속성과의 직접 상관 (개발 구간만)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import ROOT, baseline_logit, load, log, record
X, y, fold, dev, num, cat = load()
z = baseline_logit(); p = 1/(1+np.exp(-z)); g, h = y-p, p*(1-p)
t = pd.DataFrame({"inc": X.monthly_income, "g": g, "h": h, "n": 1})[dev].groupby("inc").sum(); t["e"] = t.g/(t.h+5)
o = pd.read_csv(ROOT/"data/original/files/employee_attrition_hr_2026.csv"); o["y"] = (o.attrition=="Yes").astype(int)
D = pd.get_dummies(o.drop(columns=["employee_id","attrition","y"]), drop_first=True).astype(float)
q = LogisticRegression(C=0.05, max_iter=2000).fit(S:=StandardScaler().fit_transform(D), o.y).predict_proba(S)[:,1]
o["risk"] = np.log(q/(1-q)); o["surprise"] = o.y - q
rng = np.random.default_rng(0)
def test(name, col):
    m = o.groupby("monthly_income")[col].mean(); j = t.index.intersection(m.index); w = t.h[j].to_numpy()
    a, b = t.e[j].to_numpy(), m[j].to_numpy()
    c = lambda b: np.sum(w*(a-np.average(a,weights=w))*(b-np.average(b,weights=w)))/np.sqrt(np.sum(w*(a-np.average(a,weights=w))**2)*np.sum(w*(b-np.average(b,weights=w))**2))
    r = c(b); null = np.array([c(rng.permutation(b)) for _ in range(400)])
    log(f"소득 값 효과 vs 원본 {name}: 상관 {r:+.3f}, 섞었을 때 표준편차 {null.std():.3f} (z={r/null.std():+.1f}, 값 {len(j)}개)")
    record("income_origin", name, corr=float(r), z=float(r/null.std()))
for n, c in (("퇴사 라벨","y"),("예측 위험","risk"),("예상 밖 정도(라벨-예측)","surprise")): test(n, c)
for c in num:
    if c != "monthly_income": test(c, c)
no = ~t.index.isin(o.monthly_income); log(f"원본에 없는 소득 값: {no.sum()}개, 평균 효과 {np.average(t.e[no], weights=t.h[no]):+.4f} / 있는 값 {np.average(t.e[~no], weights=t.h[~no]):+.4f}")
