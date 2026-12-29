"""효과 분리와 앙상블 비교 (개발 구간만), 그리고 마지막 30% 구간 확인.

python xgb_study/ensemble.py                       저장된 예측으로 효과 분리표와 조합 비교를 갱신한다
python xgb_study/ensemble.py --confirm 키1 키2 ..   최종 조합 하나를 30% 구간에서 한 번만 계산한다
python xgb_study/ensemble.py --submit 키1 키2 ..    제출 파일을 submissions/에 만든다(Kaggle에 올리지는 않는다)
"""
import itertools
import json
import sys

import study
from study import OLD_OOF, OOF, OUT, ROOT, auc, load, load_oof, log, logit, np, pd, record

NAMES = {"base": "CatBoost 깊이 6·원본", "v2": "CatBoost 깊이 6·V2", "cat_d3": "CatBoost 깊이 3·원본", "cat_d3_income": "CatBoost 깊이 3·V2", "lgb7": "LightGBM 잎 7·원본",
         "xgb_d3__token": "XGBoost 깊이 3·토큰 보정", "cat_d3__token": "CatBoost 깊이 3·토큰 보정", "lgb7__token": "LightGBM 잎 7·토큰 보정"}
OLD_BEST = ("v2", "cat_d3_income", "lgb7")


def title(key):
    if key in NAMES:
        return NAMES[key]
    import features
    from train import MODELS
    m, f = key.split("__")
    return f"{MODELS[m][0]}·{features.SETS[f]['title']}"


def have(key):
    return key in ("base", "v2") or (OOF / f"{key}.npy").exists() or (OLD_OOF / f"{key}.npy").exists()


def explore():
    X, y, fold, dev, num, cat = load()
    keys = [k for k in dict.fromkeys(list(NAMES) + sorted(p.stem for p in OOF.glob("*__*.npy") if not p.stem.endswith("_test") and "@" not in p.stem)) if have(k)]
    Z = {k: load_oof(k)[dev] for k in keys}
    y, fold = y[dev], fold[dev]
    base = auc(y, Z["base"])
    fb = [auc(y[fold == k], Z["base"][fold == k]) for k in range(5)]
    score = lambda c: auc(y, sum(Z[k] for k in c)) - base
    single = {k: score((k,)) for k in keys}

    # 효과 분리: 같은 깊이 3에서 모델만, Feature만, 둘 다 바꿨을 때
    grid = {"CatBoost 깊이 3": {"원본 27개": "cat_d3", "V2": "cat_d3_income", "소득 토큰 보정": "cat_d3__token"},
            "XGBoost 깊이 3": {"원본 27개": "xgb_d3__base", "V2": "xgb_d3__v2", "소득 토큰 보정": "xgb_d3__token"}}
    cols = [c for c in grid["CatBoost 깊이 3"] if any(g[c] in Z for g in grid.values())]
    study._edit("results.json", lambda r: r.update(factorial={
        "note": "깊이 3으로 맞춘 두 모델입니다. 옆 칸과의 차이는 Feature의 효과, 위아래 칸의 차이는 모델의 효과입니다. 기준 CatBoost 대비 점수(개발 구간)입니다.",
        "cols": cols, "rows": [{"name": m, "cells": [{"delta": single[g[c]]} if g[c] in Z else None for c in cols]} for m, g in grid.items()],
        "lines": (r.get("factorial") or {}).get("lines", [])}))

    # 검증에서 채택하지 않은 Feature(지문을 트리에 넣은 것, 대조용)는 조합 후보에서 뺀다
    pool = [k for k in keys if not any(k.endswith(s) for s in ("__fpnull", "__eb", "__fp"))]
    found = sorted(((score(c), c) for n in (2, 3, 4) for c in itertools.combinations(pool, n)), reverse=True)
    up = lambda c: sum(auc(y[fold == k], sum(Z[m][fold == k] for m in c)) > b for k, b in enumerate(fb))
    out = {}
    for n in (2, 3, 4):
        for d, c in [f for f in found if len(f[1]) == n][:3]:
            out[" + ".join(map(title, c))] = dict(delta=d, note=f"{n}개 모델 평균. 5개 Fold 중 {up(c)}개에서 기준보다 높습니다.", keys=c)
    study._edit("results.json", lambda r: r.update(design=out))
    # 규칙(SELECTION_RULE.md): 5개 Fold가 모두 오른 조합 중 개발 구간 점수가 가장 높은 것
    best = next(c for d, c in found if up(c) == 5)
    pt = lambda v: f"{v * 1e4:+.1f}점".replace("-", "−")
    lines = [f"XGBoost의 효과(원본 27개, CatBoost 깊이 3 → XGBoost 깊이 3): {pt(single['xgb_d3__base'] - single['cat_d3'])}",
             f"신규 Feature의 효과: CatBoost에서 {pt(single['cat_d3__token'] - single['cat_d3'])}, XGBoost에서 {pt(single['xgb_d3__token'] - single['xgb_d3__base'])}",
             f"V2 대신 신규 Feature를 쓴 효과: CatBoost에서 {pt(single['cat_d3__token'] - single['cat_d3_income'])}, XGBoost에서 {pt(single['xgb_d3__token'] - single['xgb_d3__v2'])}",
             f"앙상블의 효과: 가장 좋은 단독 모델({pt(max(single.values()))})에서 {pt(score(best) - max(single.values()))}"]
    study._edit("results.json", lambda r: r["factorial"].update(lines=lines))
    no_xgb = max(found, key=lambda f: f[0] if not any("xgb" in k for k in f[1]) else -1)
    no_new = max(found, key=lambda f: f[0] if not any("token" in k for k in f[1]) else -1)
    drop = {"XGBoost를 모두 뺀 최고 조합": no_xgb, "신규 Feature를 모두 뺀 최고 조합": no_new, "둘 다 뺀 예전 최고 조합": (score(OLD_BEST), OLD_BEST)}
    if len(best) > 2:
        drop.update({f"최종 조합에서 {title(k)}만 뺌": (score(c := tuple(m for m in best if m != k)), c) for k in best})
    study._edit("results.json", lambda r: r.update(ablation={n: dict(delta=d, loss=score(best) - d, keys=list(c)) for n, (d, c) in drop.items()} | {"최종 조합": dict(delta=score(best), loss=0, keys=list(best))}))
    print("최종 조합", best, f"{score(best) * 1e4:+.2f}")
    print("\n".join(lines))
    for n, (d, c) in drop.items():
        print(f"{d * 1e4:+.2f} (차이 {(score(best) - d) * 1e4:.2f}) {n} {c}")
    for k, v in sorted(single.items(), key=lambda t: -t[1]):
        print(f"{v * 1e4:+.2f}  {k}")
    for n, v in out.items():
        print(f"{v['delta'] * 1e4:+.2f}  {v['keys']}  Fold {up(v['keys'])}/5")
    return Z, y, fold


def confirm(keys):
    path = OUT / "lockbox.json"
    if path.exists():
        print("이미 확인했습니다:", path.read_text(encoding="utf-8"))
        return
    X, y, fold, dev, num, cat = load()
    box = np.flatnonzero(~dev)
    y = y[box]
    z = lambda ks: np.mean([load_oof(k)[box] for k in ks], axis=0)
    new, old, base = z(keys), z(OLD_BEST), z(["base"])
    rng = np.random.default_rng(0)
    boot = [(auc(y[i], new[i]) - auc(y[i], base[i]), auc(y[i], new[i]) - auc(y[i], old[i])) for i in (rng.integers(0, len(y), len(y)) for _ in range(200))]
    q = np.percentile(boot, [2.5, 97.5], axis=0)
    ab, ao, an = auc(y, base), auc(y, old), auc(y, new)
    res = {"keys": keys, "rows": len(y), "base": ab, "old": ao, "new": an, "delta": an - ab, "ci": q[:, 0].tolist(), "over_old": an - ao, "ci_old": q[:, 1].tolist(),
           "all_rows": auc(load()[1], np.mean([load_oof(k) for k in keys], axis=0)), "all_rows_old": auc(load()[1], np.mean([load_oof(k) for k in OLD_BEST], axis=0))}
    path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    ci = lambda c: f"95% 구간 {c[0] * 1e4:+.1f} ~ {c[1] * 1e4:+.1f}점".replace("-", "−")
    record("verify", "새 조합, 기준 CatBoost 대비", delta=res["delta"], note=ci(res["ci"]))
    record("verify", "새 조합, 예전 최고 조합 대비", delta=res["over_old"], note=ci(res["ci_old"]))
    log(f"30% 구간 확인 {keys}: 기준 대비 {res['delta']:+.6f}, 예전 최고 대비 {res['over_old']:+.6f}")
    print(json.dumps(res, ensure_ascii=False, indent=1))


def submit(keys):
    sys.path.insert(0, str(ROOT / "diagnosis"))
    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")

    def test(k):
        if k in ("base", "v2"):
            folder = next((ROOT / "experiments/06_feature_discovery/digit/V2").glob("catboost_cv_*")) if k == "v2" else ROOT / "experiments/04_catboost_baseline"
            s = pd.read_csv(folder / "submission.csv")
            assert np.array_equal(s["id"], sample["id"])
            return logit(s.iloc[:, 1].to_numpy())
        p = OOF / f"{k}_test.npy"
        return np.load(p if p.exists() else OLD_OOF / f"{k}_test.npy").astype(float)
    z = np.mean([test(k) for k in keys], axis=0)
    out = sample.copy()
    out[out.columns[1]] = 1 / (1 + np.exp(-z))
    assert len(out) == len(sample) and out.notna().all().all() and out.iloc[:, 1].between(0, 1).all()
    path = ROOT / "submissions" / ("submission_20261229_" + "_".join(k.replace("__", "-") for k in keys) + ".csv")
    out.to_csv(path, index=False)
    log(f"제출 파일 {path.name}: {len(out):,}행, 평균 {out.iloc[:, 1].mean():.4f}")


if __name__ == "__main__":
    study.require("confirm" if len(sys.argv) > 1 else "separate")
    if len(sys.argv) > 1:
        {"--confirm": confirm, "--submit": submit}[sys.argv[1]](sys.argv[2:])
    else:
        explore()
