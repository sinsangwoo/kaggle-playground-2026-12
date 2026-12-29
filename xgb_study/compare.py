"""원본 27개만 쓴 CatBoost와 XGBoost의 예측을 비교한다 (개발 구간만). 사용: python xgb_study/compare.py

짝: CatBoost 깊이 3(07단계) 대 XGBoost 깊이 3. 깊이·멈추는 방법·Feature가 같아 모델 차이만 남는다.
CatBoost 깊이 6(기준)도 요약에 함께 적는다.
"""
import json

import study
from study import OOF, OUT, auc, load, load_oof, log, np, pd, record

X, y, fold, dev, num, cat = load()
D = np.flatnonzero(dev)
X, y, fold = X.iloc[D].reset_index(drop=True), y[D], fold[D]
Z = {k: load_oof(k)[D] for k in ("base", "cat_d3", "lgb7", "xgb_d3__base", "xgb_d6__base")}
c, x = Z["cat_d3"], Z["xgb_d3__base"]
sig = lambda z: 1 / (1 + np.exp(-z))
pc, px = sig(c), sig(x)
pt = lambda v: f"{v * 1e4:+.1f}점".replace("-", "−")

A = {k: auc(y, z) for k, z in Z.items()}
rng = np.random.default_rng(0)
boot = []
for _ in range(100):
    i = rng.integers(0, len(y), len(y))
    boot.append(auc(y[i], x[i]) - auc(y[i], c[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
corr = {k: np.corrcoef(x, Z[k])[0, 1] for k in Z}
half = auc(y, x + c) - max(A["cat_d3"], A["xgb_d3__base"])
half6 = auc(y, x + Z["base"]) - A["xgb_d3__base"]
half_l = auc(y, x + Z["lgb7"]) - A["xgb_d3__base"]
gap = np.abs(px - pc)
summary = {
    "점수 차이 (XGBoost 깊이 3 − CatBoost 깊이 3)": dict(value=pt(A["xgb_d3__base"] - A["cat_d3"]), note=f"행을 다시 뽑아 잰 95% 구간은 {pt(lo)} ~ {pt(hi)}입니다."),
    "예측이 얼마나 비슷한가": dict(value=f"상관 {corr['cat_d3']:.4f}", note=f"LightGBM 잎 7과는 {corr['lgb7']:.4f}, 기준 CatBoost 깊이 6과는 {corr['base']:.4f}입니다. 예측 확률의 차이는 절반의 행에서 {np.median(gap):.2%}p 이하입니다."),
    "섞으면 더 오르나": dict(value=f"CatBoost 깊이 3과 섞으면 {pt(half)}", note=f"XGBoost 단독에서 더 오른 양입니다. 기준 CatBoost 깊이 6과 섞으면 {pt(half6)}, LightGBM 잎 7과 섞으면 {pt(half_l)}입니다."),
}


def share(path):
    parts = [np.load(OOF / "folds" / f"{path}_{k}.npz", allow_pickle=True)["gain"].item() for k in range(5)]
    s = pd.DataFrame(parts).mean()
    return s / s.sum()


# CatBoost 깊이 3은 07단계에서 중요도를 저장하지 않아, 5개 Fold 평균이 있는 기준 CatBoost(깊이 6)의 값을 쓴다
ci = pd.read_csv(study.ROOT / "experiments/04_catboost_baseline/feature_importance.csv")
ci = ci.set_index("feature")["importance_mean"]
ci = ci / ci.sum()
xi = share("xgb_d3__base")
top = (ci.add(xi, fill_value=0)).sort_values(ascending=False).index[:12]
importance = [[k, float(ci.get(k, 0)), float(xi.get(k, 0))] for k in top]

seg = []
def add(label, m):
    if 5000 < m.sum() and 100 < y[m].sum() < m.sum() - 100:
        seg.append([label, int(m.sum()), auc(y[m], x[m]) - auc(y[m], c[m])])
for col, label in (("department", ""), ("work_mode", ""), ("marital_status", ""), ("job_level", "직급 ")):
    for v in sorted(X[col].unique()):
        add(f"{label}{v}", (X[col] == v).to_numpy())
for col, label in (("engagement_score", "몰입"), ("burnout_score", "소진"), ("monthly_income", "소득"), ("years_at_company", "근속")):
    q = pd.qcut(X[col], 4, labels=False, duplicates="drop").to_numpy()
    for i, t in enumerate(("하위 25%", "중하위", "중상위", "상위 25%")):
        add(f"{label} {t}", q == i)
seg.sort(key=lambda r: -abs(r[2]))


def calib(p):
    q = pd.qcut(p, 20, labels=False, duplicates="drop")
    g = pd.DataFrame({"q": q, "p": p, "y": y}).groupby("q").mean()
    return [[float(a), float(b - a)] for a, b in zip(g.p, g.y)]


d = px - pc
cuts = [(-1, -.03, "3%p 넘게 낮게"), (-.03, -.01, "1~3%p 낮게"), (-.01, .01, "거의 같게"), (.01, .03, "1~3%p 높게"), (.03, 1, "3%p 넘게 높게")]
dis = [[t, int(m.sum()), float(y[m].mean()), float(pc[m].mean()), float(px[m].mean())] for a, b, t in cuts if (m := (d > a) & (d <= b)).sum() > 50]

for k, v in {"summary": summary, "importance": {"rows": importance}, "segments": {"rows": seg[:16]}, "calibration": {"cat": calib(pc), "xgb": calib(px)}, "disagree": {"rows": dis}}.items():
    record("compare", k, **v)
study._edit("results.json", lambda r: r["compare"].update(title="깊이·Feature·멈추는 방법이 같은 CatBoost 깊이 3과 XGBoost 깊이 3을 비교했습니다. 개발 구간(70%) 기준입니다. 중요도만 CatBoost 깊이 6의 값입니다."))
print(json.dumps({"auc": A, "corr": corr, "summary": summary, "imp": importance, "seg": seg[:16], "dis": dis}, ensure_ascii=False, indent=0, default=float))
log(f"[비교] XGBoost 깊이 3 - CatBoost 깊이 3 = {A['xgb_d3__base'] - A['cat_d3']:+.6f} (95% {lo:+.6f} ~ {hi:+.6f}), 상관 {corr['cat_d3']:.4f}, 반반 {half:+.6f}")
