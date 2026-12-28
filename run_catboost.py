"""CatBoost K-Fold 학습 → 제출 파일 생성 진입점.

사용법:
    python run_catboost.py                         # 기본 설정(catboost_pipeline/config.py)으로 전체 실행
    python run_catboost.py --smoke                 # 빠른 동작 확인 (Train 2만 행, 3-Fold, 300회)
    python run_catboost.py --folds 5 --iterations 4000 --learning-rate 0.08 --tag lr008

실행 중 진행 상황 보기 (PowerShell):
    Get-Content experiments\\<실험 폴더>\\training.log -Wait -Tail 30

원칙:
    - Kaggle에 자동 업로드하지 않는다. submission.csv 생성과 검증까지만 한다.
    - 실행마다 새 실험 폴더를 만들고 이전 실행 결과를 덮어쓰지 않는다.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from catboost_pipeline.config import PipelineConfig
from catboost_pipeline.trainer import run_training


def build_config(args: argparse.Namespace) -> PipelineConfig:
    cfg = PipelineConfig()
    cb, cv, lg = cfg.catboost, cfg.cv, cfg.logging
    if args.smoke:
        cb = replace(cb, iterations=300, early_stopping_rounds=50)
        cv = replace(cv, n_splits=3)
        lg = replace(lg, log_every=25)
    if args.iterations is not None:
        cb = replace(cb, iterations=args.iterations)
    if args.learning_rate is not None:
        cb = replace(cb, learning_rate=args.learning_rate)
    if args.depth is not None:
        cb = replace(cb, depth=args.depth)
    if args.early_stopping is not None:
        cb = replace(cb, early_stopping_rounds=args.early_stopping)
    if args.folds is not None:
        cv = replace(cv, n_splits=args.folds)
    if args.log_every is not None:
        lg = replace(lg, log_every=args.log_every)
    if args.cv_seed is not None:
        cv = replace(cv, random_state=args.cv_seed)
    if args.out_root is not None:
        cfg = replace(cfg, output=replace(cfg.output, experiments_root=args.out_root.resolve()))
    data = cfg.data
    if args.features:
        data = replace(data, extra_features=tuple(f.strip() for f in args.features.split(",") if f.strip()))
    return replace(cfg, data=data, catboost=cb, cv=cv, logging=lg)


def main() -> int:
    parser = argparse.ArgumentParser(description="CatBoost K-Fold 학습 및 제출 파일 생성")
    parser.add_argument("--smoke", action="store_true", help="빠른 동작 확인용 축소 실행")
    parser.add_argument("--nrows", type=int, default=None, help="Train 앞부분 N행만 사용")
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--early-stopping", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--features", type=str, default="",
                        help="원본 뒤에 덧붙일 파생 Feature (쉼표 구분, catboost_pipeline/features.py 참고)")
    parser.add_argument("--out-root", type=Path, default=None, help="실험 폴더를 만들 상위 폴더 (기본 experiments/)")
    parser.add_argument("--cv-seed", type=int, default=None, help="K-Fold 분할 random_state (기본 42)")
    parser.add_argument("--tag", type=str, default="", help="실험 폴더 이름에 붙일 표식")
    parser.add_argument("--resume", type=Path, default=None,
                        help="중단된 실험 폴더 경로. 완료된 Fold는 저장된 모델을 재사용하고 나머지만 학습 (원래와 같은 옵션으로 실행할 것)")
    args = parser.parse_args()

    nrows = args.nrows if args.nrows is not None else (20_000 if args.smoke else None)
    tag = args.tag or ("smoke" if args.smoke else "")
    return run_training(build_config(args), nrows=nrows, tag=tag, command=" ".join(["python"] + sys.argv),
                        resume_dir=args.resume)


if __name__ == "__main__":
    sys.exit(main())
