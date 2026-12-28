"""봉인 구간(행의 30%)을 최종 조합 하나에 대해 한 번만 연다.

사용: python diagnosis/lockbox.py "이름" key1 key2 ...   (key: v2, base, 또는 oof 폴더의 파일 이름)
이미 열었으면 저장된 결과를 다시 보여줄 뿐 새로 계산하지 않는다.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from common import OOF, OUT, auc, baseline_logit, load, log, record
from step4_combine_lib import production

path = OUT / "lockbox.json"
if path.exists():
    print("이미 열었습니다:", path.read_text(encoding="utf-8"))
    raise SystemExit(0)
name, keys = sys.argv[1], sys.argv[2:]
X, y, fold, dev, num, cat = load()
box = ~dev
base = baseline_logit()
z = np.mean([base if k == "base" else production("V2") if k == "v2" else np.load(OOF / f"{k}.npy").astype(float)
             for k in keys], axis=0)
idx = np.flatnonzero(box)
rng = np.random.default_rng(0)
boot = [auc(y[i], z[i]) - auc(y[i], base[i]) for i in (rng.choice(idx, len(idx)) for _ in range(200))]
res = {"name": name, "keys": keys, "rows": int(box.sum()), "base_auc": auc(y[box], base[box]),
       "delta": auc(y[box], z[box]) - auc(y[box], base[box]),
       "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
log(f"봉인 구간 {name}: {res['delta']:+.6f} (95% 구간 {res['ci95'][0]:+.6f} ~ {res['ci95'][1]:+.6f}, 행 {res['rows']:,})")
record("verify", "봉인 구간 · " + name, delta=res["delta"], note=f"95% 구간 {res['ci95'][0]:+.6f} ~ {res['ci95'][1]:+.6f}")
