from pathlib import Path

import pandas as pd

# 1. 데이터 불러오기
file_path = Path(__file__).resolve().parent.parent / "data" / "train.csv"
df = pd.read_csv(file_path)

print("=" * 55)
print("1. 데이터 기본 크기")
print("=" * 55)
print(f"• 전체 행(샘플) 수 : {df.shape[0]:,}개")
print(f"• 전체 열(변수) 수 : {df.shape[1]}개")
print(f"• 메모리 사용량    : {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")

print("\n" + "=" * 55)
print("2. 중복 행 및 결측치 요약")
print("=" * 55)
dup_count = df.duplicated().sum()
# id 컬럼을 제외한 실제 내용 기준 중복도 함께 확인
dup_no_id = df.drop(columns=["id"], errors="ignore").duplicated().sum()
total_missing = df.isnull().sum().sum()

print(f"• 전체 열 기준 중복 행 수   : {dup_count:,}개")
print(f"• id 제외 기준 중복 행 수   : {dup_no_id:,}개")
print(f"• 전체 결측치 총합          : {total_missing:,}개")

print("\n" + "=" * 55)
print("3. 컬럼별 자료형 및 결측치·고유값 상세")
print("=" * 55)
# 출력이 잘리지 않도록 설정
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

summary_df = pd.DataFrame({
    "자료형": df.dtypes.astype(str),
    "결측치(개)": df.isnull().sum(),
    "결측치(%)": (df.isnull().mean() * 100).round(2),
    "고유값(개)": df.nunique()
})
print(summary_df)

print("\n" + "=" * 55)
print("4. 타깃 변수(이탈자 / 비이탈자) 비율")
print("=" * 55)
target_col = "attrition"

if target_col in df.columns:
    counts = df[target_col].value_counts(dropna=False)
    ratios = df[target_col].value_counts(normalize=True, dropna=False) * 100

    # 자주 쓰이는 값(0/1, No/Yes)을 한글 라벨로 매핑 (그 외 값은 원래 값 유지)
    label_map = {
        0: "비이탈자 (0)", 1: "이탈자 (1)",
        "0": "비이탈자 (0)", "1": "이탈자 (1)",
        "No": "비이탈자 (No)", "Yes": "이탈자 (Yes)"
    }

    target_summary = pd.DataFrame({
        "인원수(명)": counts,
        "비율(%)": ratios.round(2)
    })
    target_summary.index = [label_map.get(idx, str(idx)) for idx in target_summary.index]
    print(target_summary)

    # 불균형 정도 확인 (다수 클래스 / 소수 클래스)
    if len(counts) == 2 and counts.min() > 0:
        imbalance_ratio = counts.max() / counts.min()
        print(f"\n• 클래스 불균형 비율 (다수:소수) : {imbalance_ratio:.2f} : 1")
else:
    print(f"• '{target_col}' 컬럼을 찾을 수 없습니다. 컬럼명을 확인해 주세요.")