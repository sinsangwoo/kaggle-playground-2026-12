"""08단계 보고서의 표와 그림을 저장된 예측에서 다시 만든다. 사용: python xgb_study/report_data.py

학습하지 않는다. 30% 구간은 이미 저장된 lockbox.json의 값만 쓰고 새로 계산하지 않는다(개발 구간만 사용).
"""
import json

import matplotlib
import study
from study import OUT, ROOT, auc, load, load_oof, np, pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#b4b2aa", "figure.facecolor": "white", "savefig.dpi": 150})
BLUE, ORANGE, GRAY, INK = "#2a78d6", "#eb6834", "#b4b2aa", "#121211"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
NEW, OLD = ("v2", "cat_d3__token", "xgb_d3__token", "xgb_d3__v2"), ("v2", "cat_d3_income", "lgb7")
NAME = {"v2": "CatBoost 깊이 6·V2", "cat_d3__token": "CatBoost 깊이 3·보정", "xgb_d3__token": "XGBoost 깊이 3·보정", "xgb_d3__v2": "XGBoost 깊이 3·V2"}

X, y, fold, dev, num, cat = load()
D = np.flatnonzero(dev)
X, y, fold = X.iloc[D].reset_index(drop=True), y[D], fold[D]
Z = {k: load_oof(k)[D] for k in ("base", "cat_d3", "cat_d3_income", "lgb7", "v2", "xgb_d3__base", "xgb_d3__v2", "xgb_d3__fp", "xgb_d3__eb", "cat_d3__token", "xgb_d3__token", "lgb7__token")}
Z["new"], Z["old"] = np.mean([Z[k] for k in NEW], 0), np.mean([Z[k] for k in OLD], 0)
sig = lambda z: 1 / (1 + np.exp(-z))
A = {k: auc(y, z) for k, z in Z.items()}
fa = {k: np.array([auc(y[fold == i], z[fold == i]) for i in range(5)]) for k, z in Z.items()}

print("== Fold별 (개발 구간, 기준 대비 점)")
for k in Z:
    if k != "base":
        print(f"{k:16s} {(A[k] - A['base']) * 1e4:+6.2f} ", ((fa[k] - fa["base"]) * 1e4).round(1).tolist())
print("새 - 예전 Fold별", ((fa["new"] - fa["old"]) * 1e4).round(1).tolist())
print("eb - V2 Fold별", ((fa["xgb_d3__eb"] - fa["xgb_d3__v2"]) * 1e4).round(1).tolist())
print("base AUC", A["base"], fa["base"].round(6).tolist(), "행", len(y))

print("== 구성 모델 상관")
print(pd.DataFrame(np.corrcoef([Z[k] for k in NEW]), NEW, NEW).round(4).to_string())

print("== 보정의 크기")
off = load_oof("offset_token")[D]
p0, p1 = sig(Z["xgb_d3__base"]), sig(Z["xgb_d3__token"])
print("logit 표준편차", off.std().round(4), "5~95%", np.percentile(off, [5, 50, 95]).round(3), "최소/최대", off.min().round(3), off.max().round(3))
print("확률 변화 절댓값: 중앙", np.median(abs(p1 - p0)).round(5), "평균", abs(p1 - p0).mean().round(5), "95%", np.percentile(abs(p1 - p0), 95).round(5))
n = X["monthly_income"].value_counts()
print("소득 값 종류", len(n), "값당 행 수 중앙", n.median(), "5~95%", np.percentile(n, [5, 95]), "상위 10% 값이 차지하는 행", round(n.head(len(n) // 10).sum() / len(y), 3))
q = pd.qcut(off, 10, labels=False)
t = pd.DataFrame({"q": q, "off": off, "y": y, "p0": p0, "p1": p1}).groupby("q").mean()
print(t.round(4).to_string())

print("== 보정(확률)", )
def ece(z):
    p = sig(z)
    b = pd.qcut(p, 20, labels=False)
    g = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float((abs(g.p - g.y) * g.n).sum() / g.n.sum())
ll = lambda z: float(-(y * np.log(sig(z)) + (1 - y) * np.log(1 - sig(z))).mean())
for k in ("base", "old", "new"):
    print(k, "ECE", round(ece(Z[k]), 5), "logloss", round(ll(Z[k]), 6), "AUC", round(A[k], 6))

print("== 집단별 새 - 예전 (점)")
seg = []
for c in ("department", "work_mode", "job_level"):
    for v in sorted(X[c].unique()):
        m = (X[c] == v).to_numpy()
        seg.append((f"{c}={v}", int(m.sum()), (auc(y[m], Z["new"][m]) - auc(y[m], Z["old"][m])) * 1e4))
qi = pd.qcut(X["monthly_income"].map(n), 4, labels=False).to_numpy()
for i in range(4):
    m = qi == i
    seg.append((f"소득 값의 행 수 {i + 1}분위 (중앙 {int(np.median(X['monthly_income'].map(n)[m]))}행)", int(m.sum()), (auc(y[m], Z["xgb_d3__token"][m]) - auc(y[m], Z["xgb_d3__base"][m])) * 1e4))
for s in seg:
    print(f"{s[0]:44s} {s[1]:8,d} {s[2]:+.1f}")

R = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
print("== 학습 시간·반복", {k: (v.get("minutes"), v.get("up")) for k, v in R["model"].items()})
for f in sorted((OUT / "progress").glob("*.json")):
    j = json.loads(f.read_text(encoding="utf-8"))
    print(j["title"], [r["iterations"] for r in j["results"]])
L = json.loads((OUT / "lockbox.json").read_text(encoding="utf-8"))


def hbar(path, rows, title, xlabel, mark=None, width=8.4):
    """rows: [(이름, 값, 색)] 위에서 아래로."""
    fig, ax = plt.subplots(figsize=(width, 0.46 * len(rows) + 1.3))
    names, vals, cols = zip(*rows[::-1])
    ax.barh(names, vals, color=cols, height=0.55)
    span = max(vals)
    for i, v in enumerate(vals):
        ax.text(v + span * 0.012, i, f"{v:+.1f}", va="center", color=INK)
    if mark is not None:
        ax.axvline(mark[0], color=INK, lw=1)
        ax.text(mark[0], len(rows) - 0.35, mark[1], ha="center", fontsize=9.5)
    ax.set_xlim(0, span * 1.1)
    ax.set_title(title, loc="left", fontsize=13, pad=18)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(FIG / path)
    plt.close(fig)


d = lambda k: (A[k] - A["base"]) * 1e4
hbar("01_scores.png", [("새 조합: 네 모델 평균", d("new"), BLUE), ("XGBoost 깊이 3·보정", d("xgb_d3__token"), BLUE), ("XGBoost 깊이 3·V2", d("xgb_d3__v2"), BLUE),
     ("예전 최고: 세 모델 평균", d("old"), GRAY), ("CatBoost 깊이 3·보정", d("cat_d3__token"), BLUE), ("XGBoost 깊이 3·원본 27개", d("xgb_d3__base"), BLUE),
     ("CatBoost 깊이 3·V2", d("cat_d3_income"), GRAY), ("CatBoost 깊이 3·원본 27개", d("cat_d3"), GRAY)],
     "XGBoost와 보정을 더할수록 점수가 올랐다", "기준 CatBoost 대비 점수 (1점 = AUC 0.0001, 개발 구간). 파란색: 이번 실험, 회색: 예전 결과")

V = R["validation"]
g = lambda k: V[k]["gain"] * 1e4
hbar("02_validation.png", [("값 + 끝 세 자리 + 지문 (채택)", g("값 + 끝 세 자리 + 지문 (채택안)"), BLUE), ("값 + 지문", g("값 + 지문"), BLUE), ("값 + 끝 세 자리", g("값 + 끝 세 자리"), BLUE), ("값 보정만", g("값 보정만"), BLUE),
     ("가짜 끝 세 자리 (10개 중 최대)", g("끝 세 자리를 섞은 대조 (10개 중 최대)"), GRAY), ("가짜 지문 (10개 중 최대)", g("지문을 섞은 대조 (10개 중 최대)"), GRAY)],
     "채택안은 가짜 대조보다 높지만, 상승의 대부분은 값 보정에서 온다", "예측에 더했을 때 오른 점수 (세 모델 평균)")

fig, ax = plt.subplots(figsize=(8.4, 4))
x = np.arange(5)
ax.bar(x - 0.2, (fa["old"] - fa["base"]) * 1e4, 0.38, color=GRAY, label="예전 최고 조합")
ax.bar(x + 0.2, (fa["new"] - fa["base"]) * 1e4, 0.38, color=BLUE, label="새 조합")
for i in range(5):
    ax.text(i - 0.2, (fa["old"] - fa["base"])[i] * 1e4 + 0.2, f"{(fa['old'] - fa['base'])[i] * 1e4:+.1f}", ha="center", fontsize=10)
    ax.text(i + 0.2, (fa["new"] - fa["base"])[i] * 1e4 + 0.2, f"{(fa['new'] - fa['base'])[i] * 1e4:+.1f}", ha="center", fontsize=10)
ax.set_xticks(x, [f"Fold {i + 1}" for i in range(5)])
ax.set_ylabel("기준 대비 점수")
ax.set_ylim(0, max((fa["new"] - fa["base"]) * 1e4) * 1.25)
ax.set_title("다섯 Fold 모두에서 새 조합이 예전 조합보다 높다", loc="left", fontsize=13)
ax.legend(frameon=False, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "03_folds.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.4, 4))
r0, r1 = (t.y - t.p0) * 100, (t.y - t.p1) * 100
ax.axhline(0, color=INK, lw=0.8)
ax.plot(range(1, 11), r0, "-o", color=ORANGE, lw=2, label="보정 전 XGBoost")
ax.plot(range(1, 11), r1, "-o", color=BLUE, lw=2, label="보정 후")
ax.set_xticks(range(1, 11))
ax.set_xlabel("보정값 구간 (1: 위험을 가장 많이 낮춤, 10: 가장 많이 높임)")
ax.set_ylabel("실제 퇴사율 - 예측 (%p)")
ax.set_title("보정 전에는 소득 값에 따라 예측이 한쪽으로 어긋나 있었다", loc="left", fontsize=13)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "04_correction.png")
plt.close(fig)
print("그림", sorted(p.name for p in FIG.glob("*.png")))
