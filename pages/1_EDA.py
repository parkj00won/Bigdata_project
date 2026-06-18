import streamlit as st
import plotly.express as px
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

# -----------------------------------------------
# 데이터 검증 요약
# -----------------------------------------------
st.header("데이터 검증 요약")

total_months = df[["년도", "월"]].drop_duplicates().shape[0]
total_gu = df["자치구"].nunique()
date_min = df["연월"].min()
date_max = df["연월"].max()
missing_count = int(df.isnull().sum().sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("분석 기간", f"{total_months}개월")
c2.metric("분석 자치구", f"{total_gu}개")
c3.metric("전체 행 수", f"{len(df):,}행")
c4.metric("전체 결측치", f"{missing_count:,}개")

st.info(
    f"분석 데이터는 {date_min.strftime('%Y-%m')}부터 {date_max.strftime('%Y-%m')}까지의 "
    f"월별 자치구 신고건수로 구성되어 있습니다. "
    f"원본 wide format 데이터를 long format으로 변환해 분석했습니다."
)

st.divider()

# -----------------------------------------------
# ① 불편신고 데이터 (메인)
# -----------------------------------------------
st.header("① 불편신고 데이터")

st.subheader("데이터 크기")
col_r, col_a = st.columns(2)
col_r.metric("원본 데이터", f"{raw_df.shape[0]}행 × {raw_df.shape[1]}열")
col_a.metric("분석용 데이터", f"{df.shape[0]}행 × {df.shape[1]}열")
st.caption(
    "분석용 데이터의 행 수가 원본보다 많은 이유: "
    "원본은 자치구를 열로 펼친 wide format 구조이며, "
    "이를 자치구·신고건수 쌍의 long format으로 변환하면서 행 수가 자치구 수만큼 늘어났습니다."
)

with st.expander("원본 데이터 미리보기"):
    st.dataframe(raw_df.head(), use_container_width=True)

with st.expander("분석용 데이터 미리보기"):
    st.dataframe(df.head(), use_container_width=True)

st.subheader("결측치 확인")
st.write(
    "분석용 데이터의 모든 컬럼에 결측치가 없습니다. "
    "원본 데이터 자체가 자치구·월별로 빠짐없이 신고건수를 기록하고 있으며, "
    "long format 변환 과정에서도 행 누락이 발생하지 않았습니다."
)

st.subheader("신고건수 기초통계")
desc = df["신고건수"].describe()
s1, s2, s3 = st.columns(3)
s1.metric("평균", f"{desc['mean']:.1f}건")
s2.metric("중앙값", f"{desc['50%']:.1f}건")
s3.metric("표준편차", f"{desc['std']:.1f}건")
s4, s5, s6 = st.columns(3)
s4.metric("최솟값", f"{int(desc['min'])}건")
s5.metric("최댓값", f"{int(desc['max'])}건")
s6.metric("총 데이터 수", f"{int(desc['count']):,}건")

st.subheader("신고건수 분포 및 이상치 확인")
fig_hist = px.histogram(
    df, x="신고건수", nbins=60,
    title="신고건수 분포 (히스토그램)",
    labels={"신고건수": "신고건수 (건)", "count": "빈도 (자치구·월 조합 수)"},
)
fig_hist.update_layout(bargap=0.05)
st.plotly_chart(fig_hist, use_container_width=True)

Q1 = df["신고건수"].quantile(0.25)
Q3 = df["신고건수"].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
outlier_count = (df["신고건수"] > upper_bound).sum()
outlier_pct = outlier_count / len(df) * 100
st.info(
    f"**그래서 무엇?** 분포가 오른쪽으로 치우쳐(right-skewed) 있습니다. "
    f"대부분의 자치구·월 조합은 낮은 신고건수를 보이지만, "
    f"IQR 기준 상한({upper_bound:.0f}건)을 초과하는 이상치가 "
    f"**{outlier_count:,}건({outlier_pct:.1f}%)** 존재합니다. "
    f"특정 자치구의 특정 월에 신고가 집중되는 현상을 반영합니다."
)

st.subheader("자치구별 평균 신고건수 비교")
gu_avg = (
    df.groupby("자치구")["신고건수"]
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)
gu_avg.columns = ["자치구", "월평균 신고건수"]
fig_bar = px.bar(
    gu_avg, x="자치구", y="월평균 신고건수",
    title="자치구별 월평균 신고건수",
    color="월평균 신고건수",
    color_continuous_scale="Reds",
)
fig_bar.update_layout(xaxis_tickangle=-45, coloraxis_showscale=False)
st.plotly_chart(fig_bar, use_container_width=True)

top_gu = gu_avg.iloc[0]
bot_gu = gu_avg.iloc[-1]
ratio = top_gu["월평균 신고건수"] / bot_gu["월평균 신고건수"]
st.info(
    f"**그래서 무엇?** "
    f"**{top_gu['자치구']}**({top_gu['월평균 신고건수']:.0f}건)이 가장 많고, "
    f"**{bot_gu['자치구']}**({bot_gu['월평균 신고건수']:.0f}건)이 가장 적어 "
    f"최대 **{ratio:.1f}배** 차이가 납니다. "
    f"자치구마다 민원 수준이 크게 다르므로 단순 총량이 아닌 상대적 비교가 필요합니다."
)

st.subheader("연도별 신고건수 추이")
yearly = (
    df[df["년도"] < df["년도"].max()]  # 마지막 연도는 데이터가 불완전하므로 제외
    .groupby("년도")["신고건수"]
    .sum()
    .reset_index()
)
yearly.columns = ["년도", "연간 총 신고건수"]
fig_line = px.line(
    yearly, x="년도", y="연간 총 신고건수",
    title="연도별 서울시 총 신고건수 추이",
    markers=True,
)
fig_line.update_traces(line_color="#E05C2A", marker_color="#E05C2A")
st.plotly_chart(fig_line, use_container_width=True)

peak_year = int(yearly.loc[yearly["연간 총 신고건수"].idxmax(), "년도"])
peak_val = int(yearly["연간 총 신고건수"].max())
st.info(
    f"**그래서 무엇?** 신고건수는 연도별로 증감 패턴이 뚜렷합니다. "
    f"**{peak_year}년**에 연간 총 **{peak_val:,}건**으로 가장 많았습니다. "
    f"이러한 장기 추이를 확인함으로써, 시계열 예측 모델에 연도 특성이 유효한 입력임을 알 수 있습니다."
)

st.subheader("EDA 발견")
st.info(
    "**Wide → Long 변환**  \n"
    "원본 데이터는 자치구가 열로 펼쳐진 wide format이므로, "
    "자치구·신고건수 형태의 long format으로 변환했습니다."
)
st.info(
    "**파생 특성 산출**  \n"
    "신고건수를 기반으로 **신고집중도점수, 불편위험등급, 월별자치구순위, 관리우선지역 여부**를 "
    "새로운 파생 컬럼으로 직접 계산했습니다. "
    "이 특성들은 원본 신고건수에서 산출된 값으로, 지역별 위험도를 직관적으로 비교하기 위해 추가했습니다."
)
st.info(
    "**월별 상대 비교 중요성**  \n"
    "같은 월 안에서도 자치구별 신고건수 차이가 존재합니다. "
    "단순 총량보다 월별 순위와 평균 대비 비율을 함께 보는 것이 중요합니다."
)

st.divider()

# -----------------------------------------------
# ② 분야별 신고 현황 데이터
# -----------------------------------------------
st.header("② 분야별 신고 현황 데이터")

category_raw = load_category_raw_data()
category_df = load_category_data()

st.metric("분야별 원본 데이터 크기", f"{category_raw.shape[0]}행 × {category_raw.shape[1]}열")

with st.expander("분야별 데이터 미리보기"):
    st.dataframe(category_raw.head(), use_container_width=True)

st.subheader("결측치 확인")
st.write(
    "분야별 신고 현황 데이터에도 결측치가 없습니다. "
    "월별 분야 집계 데이터가 빠짐없이 제공되어 있으며, 전처리 과정에서 별도의 결측 보완이 필요하지 않았습니다."
)

st.subheader("주요신고분야 파생 컬럼 현황")
st.dataframe(
    category_df[["년도", "월", "총합계", "주요신고분야", "주요분야신고건수", "주요분야비중"]]
    .head(),
    use_container_width=True,
)

st.subheader("EDA 발견")
st.info(
    "**데이터 범위**  \n"
    "2012년 8월부터 2026년 5월까지 총 166개월의 서울 전체 월별 분야별 신고 현황 데이터입니다."
)
st.info(
    "**활용 방식**  \n"
    "이 데이터는 자치구별이 아니라 서울 전체 단위이므로, "
    "자치구별 위험도 해석을 보조하는 보조 데이터로 활용합니다."
)
st.info(
    "**파생 컬럼 추가**  \n"
    "`주요신고분야`와 `주요분야비중`은 원본에 없던 파생 컬럼으로, "
    "해당 월에 어떤 유형의 불편이 가장 두드러졌는지 확인할 수 있도록 신규 산출했습니다."
)

st.divider()

# -----------------------------------------------
# ③ 등록인구 데이터
# -----------------------------------------------
st.header("③ 등록인구 데이터")

population_raw = load_population_raw_data()
population_df = load_population_data()

st.metric("등록인구 원본 데이터 크기", f"{population_raw.shape[0]}행 × {population_raw.shape[1]}열")

with st.expander("등록인구 원본 미리보기"):
    st.dataframe(population_raw.head(10), use_container_width=True)

st.subheader("전처리 내용")
st.write("- 원본 데이터의 앞 2행은 통계 항목 설명 행이므로 제외하였습니다.")
st.write("- `동별(2)` 컬럼을 자치구명으로 사용하였습니다.")
st.write("- `계 (명) - 소계`에 해당하는 컬럼을 전체 등록인구수로 사용하였습니다.")
st.write("- 서울시 전체 소계 행은 제외하고 25개 자치구 데이터만 사용하였습니다.")
st.write("- 등록인구는 최신 기준 시점의 인구 규모를 반영한 보정 지표로 활용하였습니다.")
