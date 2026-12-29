"""A/B 통합 — Mission A(도메인)와 Mission B(통계) 후보를 출처를 보존한 채 합친다.

원칙 (지시문 §6):
    - 두 Mission의 분석이 모두 끝난 뒤에만 실행한다 (산출물 존재·필수 파일 확인).
    - 출처를 반드시 유지한다: "A만", "B만", "A+B(공통)".
    - 중복 후보는 한 행으로 합치되, 양쪽 근거를 각각 보존한다.
    - 우선순위를 자동 확정하지 않는다. 정렬은 출처 구분과 ID 순서일 뿐이다.
    - 새로운 통계 분석을 하지 않는다. A·B가 이미 기록한 값만 옮긴다.

B 후보 포함 기준 (B 자신의 분류 라벨을 그대로 사용, 통합 단계에서 임계값을 새로 정하지 않음):
    - interaction_candidates.csv 에서 interaction_possibility 가 "높음" 또는 "중간"으로 시작하는 행
    - nonlinear_analysis.csv 에서 pattern_class 가 "선형 근사"·"거의 무관계"가 아닌 행
    - redundancy_analysis.csv 는 후보가 아니라 중복 정보 근거로만 붙인다.

A↔B 일치 규칙 (기계적·보수적):
    - B 상호작용 쌍 {f1, f2} 가 A 후보의 '사용 컬럼'에 모두 포함되면 같은 관계를 본 것으로 보고 A+B 로 묶는다.
    - 컬럼을 일부만 공유하는 경우는 묶지 않고 '컬럼 일부 공유' 메모로만 남긴다.
    - 일치는 "같은 변수 조합을 가리켰다"는 뜻이지, 같은 수식이나 같은 효과를 확인했다는 뜻이 아니다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
A_DIR = ROOT / "mission_a_domain_discovery"
B_DIR = ROOT / "mission_b_statistical_discovery"
OUT_DIR = Path(__file__).resolve().parent

REQUIRED = {
    "A": [A_DIR / "feature_candidates.csv", A_DIR / "domain_hypotheses.csv", A_DIR / "mission_a_report.md"],
    "B": [B_DIR / "interaction_candidates.csv", B_DIR / "nonlinear_analysis.csv",
          B_DIR / "redundancy_analysis.csv", B_DIR / "mission_b_report.md"],
}


def _cols(s: str) -> set[str]:
    return {c.strip() for c in str(s).split(",") if c.strip()}


def main() -> int:
    missing = [str(p) for ps in REQUIRED.values() for p in ps if not p.exists() or p.stat().st_size == 0]
    if missing:
        print("[통합 중단] 아직 완료되지 않은 Mission 산출물이 있습니다:\n  " + "\n  ".join(missing))
        return 1

    a = pd.read_csv(A_DIR / "feature_candidates.csv")
    inter = pd.read_csv(B_DIR / "interaction_candidates.csv")
    nl = pd.read_csv(B_DIR / "nonlinear_analysis.csv")
    red = pd.read_csv(B_DIR / "redundancy_analysis.csv")

    b_int = inter[inter["interaction_possibility"].astype(str).str.match(r"^(높음|중간)")].copy()
    b_nl = nl[~nl["pattern_class"].astype(str).str.contains("선형 근사|거의 무관계")].copy()

    # B 중복 근거: feature별로 redundancy_flag 를 모은다 (high_corr_pair 는 양쪽 feature에 기록)
    red_notes: dict[str, list[str]] = {}
    for r in red.itertuples():
        flag = str(r.redundancy_flag)
        if flag in ("nan", "") or flag.startswith("낮음"):
            continue
        if r.record_type == "high_corr_pair":
            txt = f"{r.feature_1}~{r.feature_2} r={r.pearson_r:.3f} [{flag}]"
            for f in (r.feature_1, r.feature_2):
                red_notes.setdefault(f, []).append(txt)
        else:
            red_notes.setdefault(r.feature_1, []).append(f"VIF={r.vif:.2f}, R²={r.ols_r2:.3f} [{flag}]")

    def red_for(features: set[str]) -> str:
        notes = sorted({n for f in features for n in red_notes.get(f, [])})
        return " | ".join(notes) if notes else "B 중복 분석에서 해당 원본 Feature에 중간 이상 경고 없음"

    a["_cols"] = a["사용 컬럼"].map(_cols)
    rows = []
    matched_a: dict[str, list[str]] = {}
    matched_b: set[str] = set()

    for r in b_int.itertuples():
        pair = {r.feature_1, r.feature_2}
        full = a[a["_cols"].map(lambda s: pair <= s)]
        partial = a[a["_cols"].map(lambda s: bool(pair & s) and not pair <= s)]
        b_ev = (f"{r.interaction_type}; ΔAUC(in-sample)={r.delta_auc:+.5f}; LLR G={r.llr_g_stat:.1f} (df={r.df}); "
                f"가능성={r.interaction_possibility}")
        if r.interaction_type == "num_x_num" and pd.notna(getattr(r, "quad_ctrl_g_stat", None)):
            b_ev += f"; 이차항 통제 후 G={r.quad_ctrl_g_stat:.1f}, ΔAUC={r.quad_ctrl_delta_auc:+.5f}"
        if len(full):
            for fid in full["후보 ID"]:
                matched_a.setdefault(fid, []).append(r.candidate_id)
            matched_b.add(r.candidate_id)
            continue
        rows.append({
            "출처 구분": "B만",
            "A 후보 ID": "",
            "B 후보 ID": r.candidate_id,
            "관련 Feature": f"{r.feature_1}, {r.feature_2}",
            "후보 내용": f"{r.feature_1} × {r.feature_2} 상호작용 ({r.interaction_type})",
            "A 근거 (도메인)": "",
            "B 근거 (통계)": b_ev,
            "B 패턴 메모": r.pattern_note,
            "중복 가능성": red_for(pair),
            "구현 타당성 메모": "상호작용 항(곱 또는 범주별 기울기)으로 표현 가능. 구체 수식은 미결정.",
            "한계": r.statistical_limitations,
            "추가 검증 필요": r.needs_further_validation,
            "컬럼 일부 공유 A 후보": ", ".join(partial["후보 ID"]) or "없음",
        })

    for r in b_nl.itertuples():
        share = a[a["_cols"].map(lambda s: r.feature in s)]
        rows.append({
            "출처 구분": "B만",
            "A 후보 ID": "",
            "B 후보 ID": f"NL_{r.feature}",
            "관련 Feature": r.feature,
            "후보 내용": f"{r.feature} 단변량 비선형 변환(구간화 등)",
            "A 근거 (도메인)": "",
            "B 근거 (통계)": (f"pattern={r.pattern_class}; 구간 모형 ΔAUC={r.delta_auc_bin:+.5f}, "
                            f"이차 모형 ΔAUC={r.delta_auc_quad:+.5f}; G(구간 vs 선형)={r.g_bin_vs_lin:.1f}, "
                            f"FDR q={r.fdr_q_bin_vs_lin:.3g}"),
            "B 패턴 메모": f"구간별 퇴사율 범위={r.bin_rate_min:.4f}~{r.bin_rate_max:.4f}",
            "중복 가능성": red_for({r.feature}),
            "구현 타당성 메모": "구간 경계는 Train fold 안에서 정해야 함 (누수 방지).",
            "한계": "in-sample 비교; 원본 Feature를 쓰는 트리 모델은 이미 이 비선형성을 학습할 수 있음",
            "추가 검증 필요": "예(CV)",
            "컬럼 일부 공유 A 후보": ", ".join(share["후보 ID"]) or "없음",
        })

    for r in a.to_dict(orient="records"):
        fid = r["후보 ID"]
        cols = r["_cols"]
        a_ev = (f"가설 {r['도메인 가설']}: {r['가설의 근거']} | 관찰: {r['데이터에서 관찰된 결과']} | "
                f"단변량 AUC={r['univariate_roc_auc']:.4f}, "
                f"최고 구성 변수 대비 AUC강도 변화={r['auc_strength_gain_vs_best_comp']:+.4f}")
        b_ids = matched_a.get(fid, [])
        b_ev = ""
        if b_ids:
            sub = inter[inter["candidate_id"].isin(b_ids)]
            b_ev = " / ".join(
                f"{s.candidate_id}: {s.feature_1}×{s.feature_2} ΔAUC={s.delta_auc:+.5f}, G={s.llr_g_stat:.1f}, "
                f"가능성={s.interaction_possibility}" for s in sub.itertuples())
        rows.append({
            "출처 구분": "A+B(공통)" if b_ids else "A만",
            "A 후보 ID": fid,
            "B 후보 ID": ", ".join(b_ids),
            "관련 Feature": r["사용 컬럼"],
            "후보 내용": f"{r['후보 이름']} = {r['계산 방식']}",
            "A 근거 (도메인)": a_ev,
            "B 근거 (통계)": b_ev,
            "B 패턴 메모": "",
            "중복 가능성": f"A 평가: {r['기존 Feature와의 중복 가능성']} || B 근거: {red_for(cols)}",
            "구현 타당성 메모": r["계산 방식"],
            "한계": r["잠재적 한계"],
            "추가 검증 필요": r["추가 검증 필요 여부"],
            "컬럼 일부 공유 A 후보": "",
        })

    out = pd.DataFrame(rows)
    order = {"A+B(공통)": 0, "A만": 1, "B만": 2}
    out = out.sort_values(["출처 구분", "A 후보 ID", "B 후보 ID"],
                          key=lambda s: s.map(order) if s.name == "출처 구분" else s).reset_index(drop=True)
    out.insert(0, "통합 ID", [f"I{i + 1:02d}" for i in range(len(out))])
    out.to_csv(OUT_DIR / "ab_integrated_candidates.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_A_candidates": int(len(a)),
        "n_B_interaction_candidates_included": int(len(b_int)),
        "n_B_nonlinear_candidates_included": int(len(b_nl)),
        "n_B_interactions_total_screened": int(len(inter)),
        "counts_by_source": out["출처 구분"].value_counts().to_dict(),
        "A_plus_B_pairs": {k: v for k, v in matched_a.items()},
        "B_interactions_matched_to_A": sorted(matched_b),
        "note": "우선순위 미확정. 정렬은 출처 구분 → ID 순서일 뿐이다.",
    }
    (OUT_DIR / "ab_integration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
