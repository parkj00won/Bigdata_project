import streamlit as st
#기존 가이드 1종 -> 데이터 3종
from src.data_loader import (
    load_raw_data,
    load_data,
    load_category_raw_data,
    load_category_data,
    load_population_raw_data,
    load_population_data,
)
from src.features import add_features, add_population_features

st.title("1. EDA")
st.write("서울시 연도·월별 자치구 불편신고건수 데이터의 구조를 확인합니다.")

raw_df = load_raw_data()
df = add_features(load_data())

st.subheader("원본 데이터 미리보기")
st.dataframe(raw_df.head())

st.subheader("분석용 데이터 미리보기")
st.dataframe(df.head())

st.subheader("데이터 크기")
st.write(f"원본 데이터: {raw_df.shape[0]}행, {raw_df.shape[1]}열")
st.write(f"분석용 데이터: {df.shape[0]}행, {df.shape[1]}열")

st.subheader("컬럼 목록")
st.write(df.columns.tolist())

st.subheader("결측치 확인")
st.dataframe(df.isnull().sum().reset_index().rename(columns={"index": "컬럼", 0: "결측치 수"}))

st.subheader("신고건수 기초통계")
st.dataframe(df["신고건수"].describe())

st.subheader("EDA 발견")
st.markdown("""
- 원본 데이터는 자치구가 컬럼으로 펼쳐진 wide format이므로, 분석을 위해 자치구·신고건수 형태의 long format으로 변환했다.
- 신고건수를 기준으로 신고집중도점수, 불편위험등급, 월별자치구순위, 관리우선지역 여부를 새 특성으로 생성했다.
- 같은 월 안에서도 자치구별 신고건수 차이가 존재하므로, 단순 총량보다 월별 순위와 평균 대비 비율을 함께 보는 것이 중요하다.
""")

st.divider()

st.subheader("분야별 신고 현황 데이터")

category_raw = load_category_raw_data()
category_df = load_category_data()

st.write(f"분야별 원본 데이터: {category_raw.shape[0]}행, {category_raw.shape[1]}열")

st.write("분야별 데이터 미리보기")
st.dataframe(category_raw.head())

st.write("분야별 데이터 컬럼")
st.write(category_raw.columns.tolist())

st.write("분야별 데이터 결측치")
st.dataframe(
    category_raw.isnull().sum()
    .reset_index()
    .rename(columns={"index": "컬럼", 0: "결측치 수"})
)

st.write("주요신고분야 생성 결과")
st.dataframe(
    category_df[["년도", "월", "총합계", "주요신고분야", "주요분야신고건수", "주요분야비중"]]
    .head()
)

st.markdown("""
### 분야별 데이터 EDA 발견

- 분야별 신고 현황 데이터는 연도와 월을 기준으로 교통, 도로, 청소, 주택건축 등 신고 분야별 건수를 제공한다.
- 위치별 데이터와 동일하게 2012년 8월부터 2026년 5월까지 총 166개월의 데이터를 포함한다.
- 이 데이터는 자치구별 분야가 아니라 서울 전체의 월별 분야별 신고 현황이므로, 자치구별 위험도 해석을 보조하는 데이터로 활용한다.
- `주요신고분야`와 `주요분야비중`을 새로 생성해 해당 월에 어떤 유형의 불편이 가장 두드러졌는지 확인할 수 있도록 했다.
""")

st.divider()

st.subheader("등록인구 데이터")

population_raw = load_population_raw_data()
population_df = load_population_data()

st.write(f"등록인구 원본 데이터: {population_raw.shape[0]}행, {population_raw.shape[1]}열")
st.write(f"정제 후 등록인구 데이터: {population_df.shape[0]}행, {population_df.shape[1]}열")

st.write("등록인구 원본 미리보기")
st.dataframe(population_raw.head(10))

st.write("정제된 등록인구 데이터")
st.dataframe(population_df)

st.markdown("""
### 등록인구 데이터 전처리 내용

- 원본 데이터의 앞 2행은 실제 데이터가 아니라 통계 항목 설명 행이므로 제외하였다.
- `동별(2)` 컬럼을 자치구명으로 사용하였다.
- `계 (명) - 소계`에 해당하는 컬럼을 전체 등록인구수로 사용하였다.
- 서울시 전체 소계 행은 제외하고 25개 자치구 데이터만 사용하였다.
- 등록인구는 최신 기준 시점의 인구 규모를 반영한 보정 지표로 활용하였다.
""")