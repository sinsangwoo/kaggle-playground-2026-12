"""검증을 통과한 '소득 토큰 보정'을 원본 27개로 학습한 모델에 적용한다. 사용: python xgb_study/apply.py

모델을 다시 학습하지 않는다. 보정은 Fold마다 학습 Fold로만 만들었으므로, 저장된 OOF·test 예측(logit)에 더하면 된다.
"""
import study
from study import OLD_OOF, OOF, auc, load, load_oof, log, np, record, save_oof

study.require("apply")
X, y, fold, dev, num, cat = load()
base = load_oof("base")
b0 = auc(y[dev], base[dev])
off, off_test = load_oof("offset_token"), load_oof("offset_token_test")
for key, new, name in (("xgb_d3__base", "xgb_d3__token", "XGBoost 깊이 3"), ("cat_d3", "cat_d3__token", "CatBoost 깊이 3"), ("lgb7", "lgb7__token", "LightGBM 잎 7")):
    z, t = load_oof(key), load_oof(f"{key}_test")
    out = z + off
    save_oof(new, out)
    save_oof(f"{new}_test", t + off_test)
    title = f"{name} · 소득 토큰 보정"
    up = 0
    for k in range(5):
        m = fold == k
        a, b = auc(y[m], out[m]), auc(y[m], base[m])
        up += a > b
        log(f"{title} Fold {k + 1}/5 AUC {a:.6f} (기준 {b:.6f})")
    record("model", title, key=new, model=key.split("__")[0], features="token", seed="42", auc=auc(y[dev], out[dev]), delta=auc(y[dev], out[dev]) - b0,
           blend=auc(y[dev], (out + base)[dev]) - b0, up=int(up))
    print(title, f"{(auc(y[dev], z[dev]) - b0) * 1e4:+.2f} → {(auc(y[dev], out[dev]) - b0) * 1e4:+.2f}점")
