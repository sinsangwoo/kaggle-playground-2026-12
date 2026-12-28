"""CatBoost K-Fold 학습 → OOF 평가 → Test 예측 평균 → 제출 파일 작성.

실험 폴더 구조 (experiments/catboost_cv_<시각>_<id>/):
    training.log                 사람이 읽는 실시간 학습 로그 (학습 중에도 계속 늘어남)
    live_status.json             현재 진행 상태 스냅샷 (주기적으로 교체)
    run_metadata.json            설정·환경·Fold별 결과·최종 결과·오류/경고 전체 기록
    fold_<k>/model.cbm           Fold별 학습 모델
    fold_<k>/training_history.csv  Fold별 매 반복 지표
    fold_results.csv             Fold별 요약 표
    oof_predictions.csv          OOF 예측 (id, y_true, pred, fold)
    test_predictions.csv         Fold별 Test 예측과 평균
    feature_importance.csv       Fold 평균 Feature Importance
    prediction_distribution.csv  예측 확률 구간 분포
    prediction_calibration.csv   OOF 10분위 보정표
    submission.csv               Kaggle 제출 파일 (검증 실패 시 submission_FAILED_VERIFICATION.csv)
"""

from __future__ import annotations

import gc
import json
import os
import platform
import time
import traceback
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from . import analysis
from .config import PipelineConfig
from .data import load_and_prepare
from .features import add_fold_features
from .live_logger import (
    RULE, TABLE_HEADER, TABLE_LEGEND, THIN, LiveTrainingCallback, RunProgress,
    close_run_logger, dpad, fmt_duration, setup_run_logger, write_json_atomic,
)
from .submission import verify_submission, write_submission


def _env_info() -> Dict[str, str]:
    import catboost
    import sklearn
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": str(os.cpu_count()),
        "catboost": catboost.__version__,
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _kv(logger, key: str, value: Any) -> None:
    logger.info(f"  {dpad(key, 26)}: {value}")


def _check_reused_model(model: CatBoostClassifier, cfg: PipelineConfig) -> None:
    """이전 실행에서 저장된 Fold 모델이 현재 설정과 같은 하이퍼파라미터로 학습됐는지 확인한다."""
    params = model.get_all_params()
    cb = cfg.catboost
    expected = {"learning_rate": cb.learning_rate, "depth": cb.depth, "l2_leaf_reg": cb.l2_leaf_reg,
                "random_seed": cb.random_seed, "loss_function": cb.loss_function}
    mismatched = {k: (params.get(k), v) for k, v in expected.items()
                  # CatBoost는 실수 파라미터를 float32로 저장한다 (0.08 → 0.07999999821)
                  if (abs(float(params.get(k)) - float(v)) > 1e-6 if isinstance(v, float) else params.get(k) != v)}
    if mismatched:
        raise RuntimeError(f"재개 대상 모델의 하이퍼파라미터가 현재 설정과 다릅니다 (저장값, 현재값): {mismatched}")


def run_training(cfg: PipelineConfig, nrows: Optional[int] = None, tag: str = "",
                 command: str = "", resume_dir: Optional[Path] = None) -> int:
    """K-Fold 학습 전체를 실행한다.

    resume_dir를 주면 그 실험 폴더에서 이어서 학습한다. fold_<k>/model.cbm과
    training_history.csv가 모두 있는 Fold는 다시 학습하지 않고 저장된 모델을 불러와 예측만 다시 계산한다.
    (프로세스가 강제 종료되면 finally 블록도 실행되지 않으므로, 완료된 Fold를 살리는 수단이 필요하다.)
    """
    started_at = datetime.now()
    if resume_dir is not None:
        exp_dir = Path(resume_dir).resolve()
        if not exp_dir.is_dir():
            raise SystemExit(f"재개할 실험 폴더가 없습니다: {exp_dir}")
        run_id = exp_dir.name.rsplit("_", 1)[-1]
    else:
        run_id = uuid.uuid4().hex[:6]
        prefix = cfg.output.run_prefix + (f"_{tag}" if tag else "")
        exp_dir = cfg.output.experiments_root / f"{prefix}_{started_at:%Y%m%d_%H%M%S}_{run_id}"
        exp_dir.mkdir(parents=True, exist_ok=False)
    # 재개 시 같은 설정인지 대조할 수 있도록 학습 전에 설정을 먼저 남긴다
    cfg_snapshot = json.loads(json.dumps({"config": asdict(cfg), "nrows": nrows}, default=_json_default))
    cfg_path = exp_dir / "run_config.json"
    if resume_dir is not None and cfg_path.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        if saved != cfg_snapshot:
            raise SystemExit(f"재개 설정이 원래 실행 설정과 다릅니다. {cfg_path}를 확인하세요.")
    elif not cfg_path.exists():
        cfg_path.write_text(json.dumps(cfg_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path = exp_dir / cfg.logging.log_filename
    status_path = exp_dir / cfg.logging.status_filename
    logger, issues = setup_run_logger(log_path, name=f"catboost_run_{run_id}")
    t0 = time.perf_counter()

    cb_cfg = cfg.catboost
    n_folds = cfg.cv.n_splits
    meta: Dict[str, Any] = {
        "run_id": run_id,
        "experiment_dir": str(exp_dir),
        "command": command,
        "started_at": started_at.isoformat(timespec="seconds"),
        "status": "running",
        "config": asdict(cfg),
        "environment": _env_info(),
    }
    fold_results: List[Dict[str, Any]] = []
    model_save: List[Dict[str, Any]] = []
    error_info: Optional[Dict[str, str]] = None
    final: Dict[str, Any] = {}

    try:
        # ---------------- 머리말 + ③ 학습 설정 및 환경 정보 ----------------
        logger.info(RULE)
        logger.info(f"CatBoost K-Fold 학습 로그  |  run_id={run_id}  |  시작 {started_at:%Y-%m-%d %H:%M:%S}")
        logger.info(f"실험 폴더: {exp_dir}")
        if command:
            logger.info(f"실행 명령: {command}")
        if resume_dir is not None:
            logger.info("재개 실행: 이전 실행이 끝나지 못한 폴더에서 이어서 학습합니다. "
                        "모델과 학습 이력이 모두 저장된 Fold는 다시 학습하지 않습니다.")
        logger.info(RULE)
        logger.info("[③ 학습 설정 및 환경 정보]")
        _kv(logger, "Model", cfg.model_name)
        _kv(logger, "Learning Rate", cb_cfg.learning_rate)
        _kv(logger, "Depth", cb_cfg.depth)
        _kv(logger, "Iterations (최대)", f"{cb_cfg.iterations:,}")
        _kv(logger, "Loss Function", cb_cfg.loss_function)
        _kv(logger, "Eval Metric", f"{cb_cfg.eval_metric}  (조기 종료와 Best Iteration 판단 기준)")
        _kv(logger, "Random Seed", cb_cfg.random_seed)
        _kv(logger, "L2 Leaf Reg", cb_cfg.l2_leaf_reg)
        _kv(logger, "Early Stopping", f"{cb_cfg.early_stopping_rounds}회 개선 없으면 중단, use_best_model={cb_cfg.use_best_model}")
        _kv(logger, "Cross Validation", f"{'Stratified' if cfg.cv.stratified else ''}KFold n_splits={n_folds}, shuffle={cfg.cv.shuffle}, random_state={cfg.cv.random_state}")
        env = meta["environment"]
        _kv(logger, "환경", f"Python {env['python']} | catboost {env['catboost']} | scikit-learn {env['scikit-learn']} | pandas {env['pandas']} | numpy {env['numpy']}")
        _kv(logger, "플랫폼", f"{env['platform']} | CPU {env['cpu_count']}개")

        logger.info(THIN)
        logger.info("[데이터 로드 및 점검]")
        data = load_and_prepare(cfg.data, nrows=nrows)
        rep = data.report
        meta["data_report"] = rep
        _kv(logger, "Train", f"{rep['train_shape'][0]:,}행 x {rep['train_shape'][1]}열" + (f" (nrows={nrows} 제한)" if nrows else ""))
        _kv(logger, "Test", f"{rep['test_shape'][0]:,}행 x {rep['test_shape'][1]}열")
        _kv(logger, "Feature Count", f"{len(data.feature_cols) + len(data.fold_features)}개 (수치형 {len(data.numeric_cols)} / 범주형·bool {len(data.categorical_cols)}"
            + (f" / Fold별 통계 {len(data.fold_features)}: {', '.join(data.fold_features)}" if data.fold_features else "") + ")")
        _kv(logger, "범주형 Feature", ", ".join(data.categorical_cols))
        _kv(logger, "타깃 양성 비율", f"{rep['positive_ratio']:.4%} ({rep['positive_count']:,}건)")
        _kv(logger, "결측치 (Train / Test)", f"{rep['missing_values_train_features']} / {rep['missing_values_test_features']}")
        _kv(logger, "Test 미관측 범주", rep["unseen_test_categories"] or "없음")
        if rep["unseen_test_categories"]:
            logger.warning("Test에 Train에서 보지 못한 범주가 있습니다(정책=warn으로 진행): %s", rep["unseen_test_categories"])

        splitter = (StratifiedKFold if cfg.cv.stratified else KFold)(
            n_splits=n_folds, shuffle=cfg.cv.shuffle,
            random_state=cfg.cv.random_state if cfg.cv.shuffle else None,
        )
        folds = list(splitter.split(data.X, data.y))
        sizes = ", ".join(f"Fold{k + 1} {len(tr):,}/{len(va):,}" for k, (tr, va) in enumerate(folds))
        _kv(logger, "Dataset Size (학습/검증)", sizes)

        cat_idx = [data.feature_cols.index(c) for c in data.categorical_cols]
        test_pool = Pool(data.X_test, cat_features=cat_idx)
        oof = np.full(len(data.y), np.nan)
        oof_fold = np.zeros(len(data.y), dtype=np.int64)
        test_preds = np.zeros((n_folds, len(data.X_test)))
        fi_per_fold: List[Dict[str, float]] = []
        progress = RunProgress(n_folds=n_folds)

        # ---------------- ①② Fold별 학습 (실시간 기록) ----------------
        for k, (tr_idx, va_idx) in enumerate(folds, start=1):
            fold_dir = exp_dir / f"fold_{k}"
            fold_dir.mkdir(exist_ok=True)
            model_path = fold_dir / "model.cbm"
            hist_path = fold_dir / "training_history.csv"
            reuse = resume_dir is not None and model_path.exists() and hist_path.exists()
            X_tr, X_va = data.X.iloc[tr_idx], data.X.iloc[va_idx]
            fold_cols, fold_cat_idx, fold_test_pool = data.feature_cols, cat_idx, test_pool
            if data.fold_features:
                # 학습 Fold 행만으로 통계를 구해 학습·검증·Test에 적용 (검증·Test 값은 통계에 섞이지 않음)
                X_tr, X_va, X_te_k = add_fold_features(X_tr, X_va, data.X_test, data.fold_features,
                                                       insert_at=len(data.numeric_cols))
                fold_cols = list(X_tr.columns)
                fold_cat_idx = [fold_cols.index(c) for c in data.categorical_cols]
                fold_test_pool = Pool(X_te_k, cat_features=fold_cat_idx)
                del X_te_k
            train_pool = Pool(X_tr, data.y[tr_idx], cat_features=fold_cat_idx)
            valid_pool = Pool(X_va, data.y[va_idx], cat_features=fold_cat_idx)
            logger.info(RULE)

            if reuse:
                logger.info(f"[Fold {k}/{n_folds}] 이전 실행에서 완료된 Fold입니다. 저장된 모델을 불러와 예측만 다시 계산합니다 ({model_path})")
                model = CatBoostClassifier()
                model.load_model(str(model_path))
                _check_reused_model(model, cfg)
                history = pd.read_csv(hist_path).to_dict(orient="records")
                best_auc_seen = float(max(h["valid_auc"] for h in history))
                best_iter = int(history[-1]["best_iteration"])
                fold_train_sec = float(history[-1]["elapsed_sec"])
                if best_iter != int(model.tree_count_):
                    raise RuntimeError(f"Fold {k}: 기록된 Best Iteration({best_iter})과 모델 트리 수({model.tree_count_})가 다릅니다.")
            else:
                logger.info(f"[Fold {k}/{n_folds}] 학습 시작  |  학습 {len(tr_idx):,}행 (양성 {data.y[tr_idx].mean():.4%})  |  검증 {len(va_idx):,}행 (양성 {data.y[va_idx].mean():.4%})")
                if k == 1 or resume_dir is not None:
                    for line in TABLE_LEGEND:
                        logger.info(line)
                logger.info(THIN)
                logger.info(TABLE_HEADER)
                logger.info(THIN)
                callback = LiveTrainingCallback(
                    logger=logger, fold_idx=k, n_folds=n_folds, total_iterations=cb_cfg.iterations,
                    early_stopping_rounds=cb_cfg.early_stopping_rounds, log_every=cfg.logging.log_every,
                    status_every=cfg.logging.status_every, status_path=status_path, run_progress=progress,
                )
                model = CatBoostClassifier(**cb_cfg.to_model_params())
                fold_t0 = time.perf_counter()
                callback.start()
                model.fit(train_pool, eval_set=valid_pool, callbacks=[callback])
                fold_train_sec = time.perf_counter() - fold_t0
                callback.flush_last()
                history = callback.history
                best_auc_seen = callback.best_auc
                best_iter = int(model.get_best_iteration()) + 1  # CatBoost는 0부터 센다

            iterations_run = len(history)
            early_stopped = iterations_run < cb_cfg.iterations
            last = history[-1] if history else {}
            logger.info(THIN)

            # 최종 모델(use_best_model이면 Best Iteration까지 잘린 모델)로 다시 예측해 최종 지표를 계산한다
            pred_va = model.predict_proba(valid_pool)[:, 1]
            pred_tr = model.predict_proba(train_pool)[:, 1]
            test_preds[k - 1] = model.predict_proba(fold_test_pool)[:, 1]
            oof[va_idx] = pred_va
            oof_fold[va_idx] = k
            res = {
                "fold": k,
                "train_rows": len(tr_idx),
                "valid_rows": len(va_idx),
                "iterations_run": iterations_run,
                "early_stopped": early_stopped,
                "best_iteration": best_iter,
                "tree_count": int(model.tree_count_),
                "best_valid_auc_during_training": best_auc_seen,
                "final_train_auc": float(roc_auc_score(data.y[tr_idx], pred_tr)),
                "final_valid_auc": float(roc_auc_score(data.y[va_idx], pred_va)),
                "final_train_loss": float(log_loss(data.y[tr_idx], pred_tr)),
                "final_valid_loss": float(log_loss(data.y[va_idx], pred_va)),
                "last_iter_train_auc_internal": last.get("train_auc"),
                "last_iter_valid_auc": last.get("valid_auc"),
                "train_seconds": round(fold_train_sec, 2),
                "reused_from_previous_run": reuse,
            }
            if reuse and abs(res["final_valid_auc"] - best_auc_seen) > 1e-6:
                # 같은 분할·같은 모델이면 다시 계산한 검증 AUC가 학습 중 최고 기록과 같아야 한다
                raise RuntimeError(
                    f"Fold {k}: 다시 계산한 Validation AUC({res['final_valid_auc']:.6f})가 기록({best_auc_seen:.6f})과 다릅니다. "
                    "데이터 분할이나 데이터가 원래 실행과 다를 수 있습니다."
                )
            fold_results.append(res)
            if not reuse:
                pd.DataFrame(history).to_csv(hist_path, index=False)

            # 모델 저장 → 다시 불러와 예측이 같은지 확인
            save_rec: Dict[str, Any] = {"fold": k, "path": str(model_path), "saved": False, "reload_verified": False,
                                        "reused_from_previous_run": reuse}
            try:
                if not reuse:
                    model.save_model(str(model_path))
                save_rec["saved"] = model_path.exists()
                save_rec["size_bytes"] = model_path.stat().st_size
                reloaded = CatBoostClassifier()
                reloaded.load_model(str(model_path))
                probe = X_va.iloc[:2000]
                diff = float(np.max(np.abs(reloaded.predict_proba(Pool(probe, cat_features=fold_cat_idx))[:, 1] - pred_va[:2000])))
                save_rec["reload_max_abs_diff"] = diff
                save_rec["reload_verified"] = diff < 1e-9
            except Exception as exc:
                save_rec["error"] = repr(exc)
                logger.error("Fold %d 모델 저장/재검증 실패: %r", k, exc)
            model_save.append(save_rec)

            fi_vals = model.get_feature_importance(type="PredictionValuesChange")
            fi_per_fold.append(dict(zip(fold_cols, map(float, fi_vals))))

            progress.completed_fold_seconds.append(fold_train_sec)
            logger.info(f"[Fold {k}/{n_folds}] 학습 종료  |  소요 {fmt_duration(fold_train_sec)}  |  실행 반복 {iterations_run:,}/{cb_cfg.iterations:,}  |  조기 종료 {'예' if early_stopped else '아니오'}")
            logger.info(f"  Best Validation AUC     : {best_auc_seen:.6f} (Best Iteration {best_iter:,}, 최종 트리 수 {res['tree_count']:,})")
            logger.info(f"  최종 모델 Training AUC   : {res['final_train_auc']:.6f}  |  Validation AUC: {res['final_valid_auc']:.6f}  |  격차 {res['final_train_auc'] - res['final_valid_auc']:+.6f}")
            logger.info(f"  최종 모델 Training Loss  : {res['final_train_loss']:.6f}  |  Validation Loss: {res['final_valid_loss']:.6f}")
            logger.info(f"  모델 저장                : {'성공' if save_rec['saved'] else '실패'} / 재로드 예측 일치 {'확인' if save_rec['reload_verified'] else '불일치 또는 미확인'}  ({model_path.name})")
            if k < n_folds:
                remain_est = progress.overall_eta(k, 0.0, 0.0)
                logger.info(f"  남은 Fold {n_folds - k}개 예상 소요 : {fmt_duration(remain_est)} (완료된 Fold 평균 기준)")
            # 다음 Fold 전에 이번 Fold의 Pool·모델 메모리를 돌려준다 (메모리 부족 강제 종료 예방)
            del train_pool, valid_pool, model, X_tr, X_va, fold_test_pool
            gc.collect()

        # ---------------- 전체 결과 ----------------
        oof_auc = float(roc_auc_score(data.y, oof))
        oof_loss = float(log_loss(data.y, oof))
        test_mean = test_preds.mean(axis=0)
        fr = pd.DataFrame(fold_results)
        fr.to_csv(exp_dir / "fold_results.csv", index=False)
        pd.DataFrame({"id": data.train_ids, "y_true": data.y, "pred": oof, "fold": oof_fold}).to_csv(exp_dir / "oof_predictions.csv", index=False)
        tp = pd.DataFrame({"id": data.test_ids})
        for k in range(n_folds):
            tp[f"fold{k + 1}"] = test_preds[k]
        tp["mean"] = test_mean
        tp.to_csv(exp_dir / "test_predictions.csv", index=False)

        # ---------------- 학습 완료 후 분석 지표 ----------------
        logger.info(RULE)
        logger.info("[학습 완료 후 분석 ① Feature Importance] (PredictionValuesChange, Fold 평균, 합계 100)")
        fi = analysis.aggregate_feature_importance(fi_per_fold)
        fi.to_csv(exp_dir / "feature_importance.csv", index=False)
        for line in analysis.render_feature_importance(fi, cfg.logging.top_feature_importance):
            logger.info(line)

        logger.info(THIN)
        logger.info("[학습 완료 후 분석 ② Prediction Distribution]")
        dist, calib, dist_summary = analysis.prediction_distribution(oof, data.y, test_mean, cfg.logging.prediction_hist_bins)
        dist.to_csv(exp_dir / "prediction_distribution.csv", index=False)
        calib.to_csv(exp_dir / "prediction_calibration.csv", index=False)
        for line in analysis.render_distribution(dist, calib, dist_summary, n_folds):
            logger.info(line)

        # ---------------- 제출 파일 ----------------
        logger.info(THIN)
        logger.info("[제출 파일 작성 및 검증]")
        sub_path = exp_dir / cfg.output.submission_filename
        write_submission(data.test_ids, test_mean, data.sample, cfg.data, sub_path)
        verification = verify_submission(sub_path, data.sample, cfg.data)
        if not verification["all_passed"]:
            failed_path = exp_dir / "submission_FAILED_VERIFICATION.csv"
            sub_path.replace(failed_path)
            verification["file_path"] = str(failed_path)
            logger.error("제출 파일 검증 실패: %s", {k: v for k, v in verification["checks"].items() if not v})
        for name, ok in verification["checks"].items():
            logger.info(f"  {'통과' if ok else '실패'}  {name}")
        _kv(logger, "제출 파일", f"{verification['file_path']} ({verification['shape'][0]:,}행, {verification['file_size_bytes']:,} bytes)")
        _kv(logger, "예측 평균 / 최소 / 최대", f"{verification['pred_mean']:.6f} / {verification['pred_min']:.6f} / {verification['pred_max']:.6f}")

        final = {
            "oof_auc": oof_auc,
            "oof_loss": oof_loss,
            "fold_valid_auc_mean": float(fr["final_valid_auc"].mean()),
            "fold_valid_auc_std": float(fr["final_valid_auc"].std(ddof=0)),
            "fold_train_auc_mean": float(fr["final_train_auc"].mean()),
            "best_valid_auc_max": float(fr["best_valid_auc_during_training"].max()),
            "best_iteration_mean": float(fr["best_iteration"].mean()),
            "any_early_stopped": bool(fr["early_stopped"].any()),
            "submission_verification": verification,
            "prediction_distribution": dist_summary,
            "top10_features": fi.head(10)[["feature", "importance_mean"]].to_dict(orient="records"),
        }
        meta["status"] = "completed" if verification["all_passed"] else "failed_verification"

    except KeyboardInterrupt:
        meta["status"] = "interrupted"
        error_info = {"type": "KeyboardInterrupt", "message": "사용자가 실행을 중단했습니다."}
        logger.error("사용자 중단(KeyboardInterrupt)으로 학습을 멈췄습니다.")
    except Exception as exc:
        meta["status"] = "failed"
        error_info = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        logger.error("실행 중 오류가 발생했습니다: %s: %s", type(exc).__name__, exc)
        for line in traceback.format_exc().rstrip().splitlines():
            logger.error("  %s", line)
    finally:
        total_sec = time.perf_counter() - t0
        finished_at = datetime.now()
        meta.update({
            "finished_at": finished_at.isoformat(timespec="seconds"),
            "total_seconds": round(total_sec, 2),
            "fold_results": fold_results,
            "model_save": model_save,
            "final": final,
            "error": error_info,
            "warnings": list(issues.warnings),
            "errors_logged": list(issues.errors),
        })
        _write_final_section(logger, cfg, meta, fold_results, model_save, final, total_sec, log_path)
        meta["log_persistence"] = {"log_path": str(log_path), "log_size_bytes": log_path.stat().st_size if log_path.exists() else None}
        with open(exp_dir / "run_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2, default=_json_default)
        history_path = cfg.output.experiments_root / cfg.output.history_filename
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "run_id": run_id, "experiment_dir": str(exp_dir), "started_at": meta["started_at"],
                "finished_at": meta["finished_at"], "status": meta["status"], "tag": tag,
                "oof_auc": final.get("oof_auc"), "fold_valid_auc_mean": final.get("fold_valid_auc_mean"),
                "fold_valid_auc_std": final.get("fold_valid_auc_std"), "best_iteration_mean": final.get("best_iteration_mean"),
                "learning_rate": cb_cfg.learning_rate, "depth": cb_cfg.depth, "iterations": cb_cfg.iterations,
                "n_folds": n_folds, "nrows": nrows, "total_seconds": meta["total_seconds"],
            }, ensure_ascii=False, default=_json_default) + "\n")
        write_json_atomic({
            "state": meta["status"], "updated_at": finished_at.strftime("%Y-%m-%d %H:%M:%S"),
            "total_elapsed": fmt_duration(total_sec), "oof_auc": final.get("oof_auc"),
            "submission": final.get("submission_verification", {}).get("file_path"),
            "error": error_info["message"] if error_info else None,
        }, status_path)
        close_run_logger(logger)
        # 로거를 닫은 뒤 최종 크기를 다시 확인해 메타데이터에 반영한다
        meta["log_persistence"]["log_size_bytes"] = log_path.stat().st_size
        with open(exp_dir / "run_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2, default=_json_default)
        print(f"\n실험 폴더: {exp_dir}\n상태: {meta['status']}")
    return 0 if meta["status"] == "completed" else 1


def _write_final_section(logger, cfg: PipelineConfig, meta: Dict[str, Any], fold_results: List[Dict[str, Any]],
                         model_save: List[Dict[str, Any]], final: Dict[str, Any], total_sec: float,
                         log_path: Path) -> None:
    """④ 학습 종료 및 최종 결과 + 오류·경고·모델 저장·로그 보존 요약."""
    status = meta["status"]
    logger.info(RULE)
    logger.info("[④ 학습 종료 및 최종 결과]")
    _kv(logger, "학습 완료 여부", {"completed": "완료", "failed_verification": "학습 완료, 제출 파일 검증 실패",
                                "failed": "실패(오류로 중단)", "interrupted": "사용자 중단"}.get(status, status))
    _kv(logger, "완료 Fold", f"{len(fold_results)}/{cfg.cv.n_splits}")
    if fold_results:
        logger.info("  " + " | ".join([
            dpad("Fold", 4, ">"), dpad("Iter 실행", 9, ">"), dpad("Best Iter", 9, ">"),
            dpad("Best ValidAUC", 13, ">"), dpad("Final TrainAUC", 14, ">"), dpad("Final ValidAUC", 14, ">"),
            dpad("Train-Valid", 11, ">"), dpad("ValidLoss", 9, ">"), dpad("조기종료", 8, ">"), dpad("소요", 8, ">"),
        ]))
        for r in fold_results:
            logger.info(
                f"  {r['fold']:>4} | {r['iterations_run']:>9,} | {r['best_iteration']:>9,} | {r['best_valid_auc_during_training']:>13.6f} | "
                f"{r['final_train_auc']:>14.6f} | {r['final_valid_auc']:>14.6f} | {r['final_train_auc'] - r['final_valid_auc']:>+11.6f} | "
                f"{r['final_valid_loss']:>9.6f} | {dpad('예' if r['early_stopped'] else '아니오', 8, '>')} | {fmt_duration(r['train_seconds']):>8}"
            )
    if final:
        _kv(logger, "최종 Training AUC", f"{final['fold_train_auc_mean']:.6f} (Fold 평균, 최종 모델로 학습 Fold 재예측)")
        _kv(logger, "최종 Validation AUC", f"OOF 전체 {final['oof_auc']:.6f}  |  Fold 평균 {final['fold_valid_auc_mean']:.6f} ± {final['fold_valid_auc_std']:.6f}")
        _kv(logger, "Best Validation AUC", f"{final['best_valid_auc_max']:.6f} (Fold 중 최고값, Fold별 값은 위 표)")
        _kv(logger, "Best Iteration", f"평균 {final['best_iteration_mean']:,.0f} (Fold별 값은 위 표)")
        _kv(logger, "OOF Validation Loss", f"{final['oof_loss']:.6f}")
        _kv(logger, "조기 종료 여부", "한 개 이상 Fold에서 조기 종료됨" if final["any_early_stopped"] else "모든 Fold가 최대 반복까지 학습")
    _kv(logger, "전체 학습 소요 시간", fmt_duration(total_sec) + ("  (이번 프로세스 기준)" if any(r.get("reused_from_previous_run") for r in fold_results) else ""))
    if any(r.get("reused_from_previous_run") for r in fold_results):
        _kv(logger, "Fold 학습 시간 합계", f"{fmt_duration(sum(r['train_seconds'] for r in fold_results))} (이전 실행에서 재사용한 Fold 포함)")
    err = meta.get("error")
    _kv(logger, "오류 발생 여부", f"예 — {err['type']}: {err['message']}" if err else "아니오")
    warns = meta.get("warnings", [])
    _kv(logger, "경고 발생", f"{len(warns)}건")
    for w in warns[:20]:
        logger.info(f"    - {w}")
    saved_ok = sum(1 for s in model_save if s.get("saved") and s.get("reload_verified"))
    _kv(logger, "Model Save Status", f"{saved_ok}/{len(model_save)}개 Fold 모델 저장 및 재로드 검증 성공")
    for s in model_save:
        logger.info(f"    - Fold {s['fold']}: {s['path']} ({s.get('size_bytes', 0):,} bytes, 재로드 최대 오차 {s.get('reload_max_abs_diff', 'N/A')})")
    if final:
        sv = final["submission_verification"]
        _kv(logger, "제출 파일", f"{'검증 통과' if sv['all_passed'] else '검증 실패'} — {sv['file_path']}")
    _kv(logger, "Log Persistence", f"{log_path} (실행이 끝나도 실험 폴더에 보존, 메타데이터: run_metadata.json)")
    logger.info(RULE)
