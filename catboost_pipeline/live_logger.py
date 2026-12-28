"""실시간 학습 로그.

- 사람이 읽는 로그 파일(training.log): 레코드마다 바로 디스크에 쓰므로 학습 중에도
  `Get-Content training.log -Wait`(PowerShell)나 `tail -f`로 진행 상황을 볼 수 있다.
- live_status.json: 현재 진행 상태 스냅샷을 주기적으로 원자적 교체(os.replace)로 갱신한다.
- CatBoost 콜백: 매 반복의 학습/검증 AUC·Loss, 진행률, 경과·잔여 시간, 최고 검증 AUC를 기록한다.

학습 중 핵심 지표(매 반복)와 학습 완료 후 분석 지표(Feature Importance, 예측 분포)는
분리한다. 후자는 trainer/analysis 모듈이 학습이 끝난 뒤 한 번만 계산한다.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import unicodedata

RULE = "=" * 184
THIN = "-" * 184


def dwidth(text: str) -> int:
    """편집기·터미널에서 보이는 폭 (한글 같은 전각 문자는 2칸)."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(text))


def dpad(text: Any, width: int, align: str = "<") -> str:
    """보이는 폭 기준으로 공백을 채운다 (한글이 섞인 표의 열 정렬용)."""
    text = str(text)
    gap = max(width - dwidth(text), 0)
    return text + " " * gap if align == "<" else " " * gap + text


def fmt_duration(seconds: Optional[float]) -> str:
    """초를 HH:MM:SS 문자열로 바꾼다."""
    if seconds is None or seconds != seconds or seconds < 0:  # None·NaN·음수
        return "--:--:--"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def progress_bar(fraction: float, width: int = 12) -> str:
    fraction = min(max(fraction, 0.0), 1.0)
    filled = int(round(fraction * width))
    return "[" + "#" * filled + "." * (width - filled) + "]"


class IssueCounter(logging.Handler):
    """WARNING 이상 레코드를 세고 메시지를 보관한다 (최종 요약의 오류·경고 항목용)."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.warnings: List[str] = []
        self.errors: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage().strip().splitlines()[0][:300] if record.getMessage() else ""
        if record.levelno >= logging.ERROR:
            self.errors.append(msg)
        else:
            self.warnings.append(msg)


def setup_run_logger(log_path: Path, name: str = "catboost_run") -> tuple[logging.Logger, IssueCounter]:
    """파일(실시간 flush)과 콘솔에 동시에 쓰는 로거를 만든다. Python 경고도 같은 로그로 모은다."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()

    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")  # emit마다 flush된다
    file_handler.setFormatter(formatter)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    counter = IssueCounter()
    for h in (file_handler, console, counter):
        logger.addHandler(h)

    # warnings.warn(...)으로 발생한 경고를 같은 로그 파일에 남긴다
    logging.captureWarnings(True)
    warn_logger = logging.getLogger("py.warnings")
    warn_logger.propagate = False
    for h in list(warn_logger.handlers):
        warn_logger.removeHandler(h)
    for h in (file_handler, console, counter):
        warn_logger.addHandler(h)
    return logger, counter


def close_run_logger(logger: logging.Logger) -> None:
    for lg in (logger, logging.getLogger("py.warnings")):
        for h in list(lg.handlers):
            h.flush()
            lg.removeHandler(h)
            h.close()
    logging.captureWarnings(False)


def write_json_atomic(data: Dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


@dataclass
class RunProgress:
    """Fold를 넘나드는 전체 진행 정보 (전체 잔여 시간 추정용)."""

    n_folds: int
    run_start: float = field(default_factory=time.perf_counter)
    completed_fold_seconds: List[float] = field(default_factory=list)

    def overall_eta(self, fold_idx: int, fold_elapsed: float, fold_eta: float) -> float:
        remaining_folds = self.n_folds - fold_idx  # 현재 Fold 이후 남은 Fold 수
        if self.completed_fold_seconds:
            per_fold = sum(self.completed_fold_seconds) / len(self.completed_fold_seconds)
        else:
            per_fold = fold_elapsed + fold_eta
        return fold_eta + remaining_folds * per_fold


TABLE_HEADER = (
    f"{'Iter / Total':>15} | {'Progress':>21} | {'Elapsed':>8} | {'Remain':>8} | {'ms/iter':>7} | "
    f"{'TrainAUC':>8} | {'ValidAUC':>8} | {'TrainLoss':>9} | {'ValidLoss':>9} | "
    f"{'Best ValidAUC @Iter':>20} | {'Patience':>9} | {'Run Remain':>10}"
)

TABLE_LEGEND = [
    "표 항목 안내:",
    "  Iter / Total  = Current Iteration / Total Iterations (설정한 최대 반복 횟수)",
    "  Progress      = 최대 반복 대비 학습 진행률 (조기 종료되면 100%에 닿기 전에 끝날 수 있음)",
    "  Elapsed       = 이 Fold에서 지금까지 경과한 시간",
    "  Remain        = 이 Fold의 예상 잔여 시간 (최근 50회 평균 반복 시간 x 남은 반복 수, 조기 종료 시 더 짧아짐)",
    "  ms/iter       = Iteration Time, 최근 50회 평균 반복당 소요 시간(밀리초)",
    "  TrainAUC      = Training AUC (CatBoost 내부 learn 지표), ValidAUC = Validation AUC",
    "  TrainLoss     = Training Loss (Logloss), ValidLoss = Validation Loss (Logloss)",
    "  Best ValidAUC = 지금까지의 최고 Validation AUC와 그 반복(Best Iteration). 행 끝 '*'는 이번 행이 최고 기록",
    "  Patience      = 최고 기록 이후 개선 없이 지난 반복 수 / 조기 종료 기준",
    "  Run Remain    = 남은 Fold까지 포함한 전체 예상 잔여 시간",
]


def _metric(metrics: Dict[str, Dict[str, List[float]]], split: str, prefix: str) -> Optional[float]:
    for key, values in metrics.get(split, {}).items():
        if key.split(":")[0] == prefix and values:
            return float(values[-1])
    return None


class LiveTrainingCallback:
    """CatBoost `callbacks=[...]`에 넘기는 실시간 로깅 콜백.

    CatBoost는 매 반복 뒤 after_iteration(info)를 호출한다. info.metrics에는
    {"learn": {"Logloss": [...], "AUC": [...]}, "validation": {...}} 형태로 지금까지의 값이 쌓여 있다.
    """

    def __init__(
        self,
        logger: logging.Logger,
        fold_idx: int,
        n_folds: int,
        total_iterations: int,
        early_stopping_rounds: Optional[int],
        log_every: int,
        status_every: int,
        status_path: Path,
        run_progress: RunProgress,
    ) -> None:
        self.logger = logger
        self.fold_idx = fold_idx
        self.n_folds = n_folds
        self.total = total_iterations
        self.patience_limit = early_stopping_rounds
        self.log_every = max(1, log_every)
        self.status_every = max(1, status_every)
        self.status_path = status_path
        self.run_progress = run_progress
        self.history: List[Dict[str, Any]] = []
        self.best_auc = float("-inf")
        self.best_iter = 0
        self._recent: Deque[float] = deque(maxlen=50)
        self._start = time.perf_counter()
        self._last = self._start
        self._callback_errors = 0
        self._last_logged = 0
        self._last_row: Optional[tuple] = None

    def start(self) -> None:
        """fit() 직전에 호출해 시간 기준점을 다시 잡는다."""
        self._start = time.perf_counter()
        self._last = self._start

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._start

    def after_iteration(self, info: Any) -> bool:
        try:
            self._record(info)
        except Exception as exc:  # 로깅 문제로 학습이 멈추지 않도록 한다
            self._callback_errors += 1
            if self._callback_errors <= 3:
                self.logger.warning("실시간 로깅 콜백 오류(학습은 계속): %r", exc)
        return True

    def _record(self, info: Any) -> None:
        now = time.perf_counter()
        it_time = now - self._last
        self._last = now
        self._recent.append(it_time)

        metrics = info.metrics
        loss_values = metrics.get("validation", {}).get("Logloss") or metrics.get("learn", {}).get("Logloss", [])
        current = len(loss_values) if loss_values else int(info.iteration) + 1

        tr_auc = _metric(metrics, "learn", "AUC")
        va_auc = _metric(metrics, "validation", "AUC")
        tr_loss = _metric(metrics, "learn", "Logloss")
        va_loss = _metric(metrics, "validation", "Logloss")

        is_best = False
        if va_auc is not None and va_auc > self.best_auc:
            self.best_auc, self.best_iter, is_best = va_auc, current, True

        elapsed = now - self._start
        avg_it = sum(self._recent) / len(self._recent)
        remain = max(self.total - current, 0) * avg_it
        run_remain = self.run_progress.overall_eta(self.fold_idx, elapsed, remain)
        patience = current - self.best_iter

        self.history.append({
            "fold": self.fold_idx,
            "iteration": current,
            "elapsed_sec": round(elapsed, 4),
            "iteration_time_sec": round(it_time, 5),
            "train_auc": tr_auc,
            "valid_auc": va_auc,
            "train_loss": tr_loss,
            "valid_loss": va_loss,
            "best_valid_auc": self.best_auc if self.best_auc > float("-inf") else None,
            "best_iteration": self.best_iter,
        })

        self._last_row = (current, elapsed, remain, avg_it, tr_auc, va_auc, tr_loss, va_loss,
                          patience, run_remain, is_best)
        if current == 1 or current % self.log_every == 0 or current == self.total:
            self._log_row(*self._last_row)

        if current == 1 or current % self.status_every == 0:
            write_json_atomic({
                "state": "training",
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "fold": f"{self.fold_idx}/{self.n_folds}",
                "current_iteration": current,
                "total_iterations": self.total,
                "progress_pct": round(current / self.total * 100, 2),
                "fold_elapsed": fmt_duration(elapsed),
                "fold_remaining_estimate": fmt_duration(remain),
                "run_remaining_estimate": fmt_duration(run_remain),
                "iteration_time_ms": round(avg_it * 1000, 2),
                "train_auc": tr_auc,
                "valid_auc": va_auc,
                "train_loss": tr_loss,
                "valid_loss": va_loss,
                "best_valid_auc": self.best_auc if self.best_iter else None,
                "best_iteration": self.best_iter,
                "iterations_since_best": patience,
            }, self.status_path)

    def _log_row(self, current, elapsed, remain, avg_it, tr_auc, va_auc, tr_loss, va_loss,
                 patience, run_remain, is_best, note: str = "") -> None:
        frac = current / self.total
        best_txt = f"{self.best_auc:.6f} @{self.best_iter}" if self.best_iter else "-"
        pat_txt = f"{patience}/{self.patience_limit}" if self.patience_limit else f"{patience}"
        self.logger.info(
            f"{current:>6,} / {self.total:<6,} | {progress_bar(frac)} {frac*100:5.1f}% | "
            f"{fmt_duration(elapsed)} | {fmt_duration(remain)} | {avg_it*1000:7.1f} | "
            f"{_f(tr_auc, 6):>8} | {_f(va_auc, 6):>8} | {_f(tr_loss, 6):>9} | {_f(va_loss, 6):>9} | "
            f"{best_txt:>20} | {pat_txt:>9} | {fmt_duration(run_remain):>10}"
            + (" *" if is_best else "") + note
        )
        self._last_logged = current

    def flush_last(self, note: str = "  <- 마지막 반복") -> None:
        """fit()이 끝난 뒤 호출한다. 조기 종료로 마지막 반복이 표에 안 찍혔으면 찍는다."""
        if self._last_row and self._last_row[0] != self._last_logged:
            self._log_row(*self._last_row, note=note)


def _f(value: Optional[float], digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"
