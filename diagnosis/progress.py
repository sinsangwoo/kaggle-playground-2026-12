"""학습 작업이 진행상황을 남기는 공통 도구. 모든 학습 스크립트는 이것을 써야 화면에 보인다 (DASHBOARD.md).

    job = Job("cat_d3", "CatBoost 깊이 3", folds=5, max_iter=8000)
    job.start_fold(1)
    job.step(iteration, auc)          # 학습 중 콜백에서 호출. 2초에 한 번만 파일에 쓴다.
    job.end_fold(1, auc, base_auc)
    job.finish()
"""
import json
import os
import time
from datetime import datetime

from common import OUT

DIR = OUT / "progress"


def _now():
    return f"{datetime.now():%Y-%m-%d %H:%M:%S}"


class Job:
    def __init__(self, key, title, folds=5, max_iter=None):
        DIR.mkdir(parents=True, exist_ok=True)
        self.path = DIR / f"{key}.json"
        self.data = {"key": key, "title": title, "status": "running", "pid": os.getpid(), "folds": folds,
                     "max_iter": max_iter, "fold": 0, "iteration": 0, "auc": None, "curve": [], "results": [],
                     "started": _now(), "started_ts": time.time(), "updated_ts": time.time()}
        self._last = 0.0
        self.write()

    def write(self):
        self.data["updated_ts"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        for _ in range(5):                    # 화면 서버가 읽는 순간과 겹치면 Windows에서 잠깐 거부된다
            try:
                tmp.replace(self.path)
                return
            except PermissionError:
                time.sleep(0.1)

    def start_fold(self, fold):
        self.data.update(fold=fold, iteration=0, auc=None, curve=[])
        self.write()

    def step(self, iteration, auc):
        self.data.update(iteration=iteration, auc=auc)
        curve = self.data["curve"]
        if not curve or iteration - curve[-1][0] >= 50:
            curve.append([iteration, round(float(auc), 6)])
        if time.time() - self._last >= 2:
            self._last = time.time()
            self.write()

    def end_fold(self, fold, auc, base_auc):
        self.data["results"].append({"fold": fold, "auc": auc, "base": base_auc, "iterations": self.data["iteration"],
                                     "seconds": time.time() - self.data["started_ts"]})
        self.write()

    def finish(self, status="done"):
        self.data["status"] = status
        self.write()


class CatBoostProgress:
    def __init__(self, job, metric="AUC"):
        self.job, self.metric = job, metric

    def after_iteration(self, info):
        self.job.step(info.iteration, info.metrics["validation"][self.metric][-1])
        return True


def lightgbm_progress(job):
    def callback(env):
        job.step(env.iteration + 1, env.evaluation_result_list[0][2])
    return callback
