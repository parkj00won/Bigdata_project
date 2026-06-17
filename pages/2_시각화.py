import streamlit as st
import plotly.express as px
from src.data_loader import (
    load_data,
    load_category_data,
    load_category_long_data,
    load_population_data,
)
from src.features import add_features, add_population_features

st.title("2. 시각화")
st.write("자치구별·시기별 불편신고 집중 패턴을 시각화합니다.")

df = add_features(load_data())

population_df = load_population_data()
df = df.merge(population_df, on="자치구", how="left")
df = add_population_features(df)

st.subheader("1) 자치구별 총 신고건수 TOP10")

gu_total = (
    df.groupby("자치구", as_index=False)["신고건수"]
    .sum()
    .sort_values("신고건수", ascending=False)
)

fig1 = px.bar(
    gu_total.head(10),
    x="자치구",
    y="신고건수",
    title="자치구별 총 불편신고건수 TOP10"
)
st.plotly_chart(fig1, use_container_width=True)

st.info("인사이트: 불편신고는 모든 자치구에 균등하게 분포하기보다 특정 자치구에 더 많이 집중될 수 있습니다.")

st.subheader("2) 월별 전체 신고건수 추이")

monthly = (
    df.groupby("연월", as_index=False)["신고건수"]
    .sum()
    .sort_values("연월")
)

fig2 = px.line(
    monthly,
    x="연월",
    y="신고건수",
    markers=True,
    title="월별 서울 전체 불편신고건수 추이"
)
st.plotly_chart(fig2, use_container_width=True)

st.info("인사이트: 월별 추이를 보면 특정 시기에 신고가 증가하거나 감소하는 패턴을 확인할 수 있습니다.")

st.subheader("3) 계절별 평균 신고건수")

season_avg = (
    df.groupby("계절", as_index=False)["신고건수"]
    .mean()
)

season_order = ["봄", "여름", "가을", "겨울"]
season_avg["계절"] = season_avg["계절"].astype("category")
season_avg["계절"] = season_avg["계절"].cat.set_categories(season_order, ordered=True)
season_avg = season_avg.sort_values("계절")

fig3 = px.bar(
    season_avg,
    x="계절",
    y="신고건수",
    title="계절별 평균 불편신고건수"
)
st.plotly_chart(fig3, use_container_width=True)

st.info("인사이트: 계절별 평균 신고건수를 비교하면 생활환경 불편이 특정 계절에 더 많이 발생하는지 확인할 수 있습니다.")

st.subheader("4) 불편 위험등급 분포")

risk_count = df["불편위험등급"].value_counts().reset_index()
risk_count.columns = ["불편위험등급", "건수"]

fig4 = px.bar(
    risk_count,
    x="불편위험등급",
    y="건수",
    title="불편 위험등급 분포"
)
st.plotly_chart(fig4, use_container_width=True)

st.info("인사이트: 위험등급을 통해 단순 신고건수를 관리 우선순위로 변환할 수 있습니다.")

st.subheader("자치구별 상세 조회")

selected_gu = st.selectbox("자치구를 선택하세요", sorted(df["자치구"].unique()))

gu_df = df[df["자치구"] == selected_gu].sort_values("연월")

fig5 = px.line(
    gu_df,
    x="연월",
    y="신고건수",
    markers=True,
    title=f"{selected_gu} 월별 불편신고건수 추이"
)
st.plotly_chart(fig5, use_container_width=True)

st.subheader("5) 연도별 월평균 신고건수")

year_avg = (
    df.groupby("년도", as_index=False)["신고건수"]
    .mean()
    .sort_values("년도")
)

fig6 = px.line(
    year_avg,
    x="년도",
    y="신고건수",
    markers=True,
    title="연도별 월평균 불편신고건수"
)

st.plotly_chart(fig6, use_container_width=True)

st.info(
    "인사이트: 2026년은 일부 월만 포함되어 있으므로 연도별 총합보다 월평균으로 비교하는 것이 더 적절합니다."
)

st.divider()

st.header("분야별 신고 현황 분석")
st.write("서울 전체 기준으로 월별 주요 불편 유형을 확인합니다.")

category_df = load_category_data()
category_long = load_category_long_data()

st.subheader("6) 전체 기간 분야별 총 신고건수")

category_total = (
    category_long.groupby("신고분야", as_index=False)["신고건수"]
    .sum()
    .sort_values("신고건수", ascending=False)
)

fig7 = px.bar(
    category_total,
    x="신고분야",
    y="신고건수",
    title="전체 기간 분야별 신고건수"
)

st.plotly_chart(fig7, use_container_width=True)

st.info("인사이트: 분야별 신고건수를 비교하면 서울 시민들이 어떤 유형의 생활 불편을 가장 많이 신고했는지 확인할 수 있습니다.")

st.subheader("7) 월별 주요 신고 분야 변화")

main_category_monthly = category_df[["연월", "주요신고분야", "주요분야신고건수", "주요분야비중", "총합계"]].copy()

fig8 = px.scatter(
    main_category_monthly,
    x="연월",
    y="주요분야비중",
    color="주요신고분야",
    size="주요분야신고건수",
    title="월별 주요 신고 분야와 비중"
)

st.plotly_chart(fig8, use_container_width=True)

st.info("인사이트: 월별 주요 신고 분야를 보면 특정 시기에 어떤 불편 유형이 두드러졌는지 확인할 수 있습니다.")

st.subheader("8) 선택 월의 분야별 신고 구성")

selected_year_cat = st.selectbox("분야별 연도 선택", sorted(category_df["년도"].unique(), reverse=True), key="cat_year")
selected_month_cat = st.selectbox("분야별 월 선택", list(range(1, 13)), key="cat_month")

selected_category = category_long[
    (category_long["년도"] == selected_year_cat) &
    (category_long["월"] == selected_month_cat)
].sort_values("신고건수", ascending=False)

if selected_category.empty:
    st.warning("선택한 연도와 월의 분야별 데이터가 없습니다.")
else:
    fig9 = px.bar(
        selected_category,
        x="신고분야",
        y="신고건수",
        title=f"{selected_year_cat}년 {selected_month_cat}월 분야별 신고건수"
    )

    st.plotly_chart(fig9, use_container_width=True)

    top_row = selected_category.iloc[0]
    st.success(
        f"{selected_year_cat}년 {selected_month_cat}월 서울 전체에서 가장 많이 접수된 신고 분야는 "
        f"'{top_row['신고분야']}'이며, 신고건수는 {int(top_row['신고건수'])}건입니다."
    )

st.divider()

st.header("인구 보정 불편 밀도 분석")
st.write("등록인구 데이터를 결합해 단순 신고건수가 아닌 인구 1만 명당 신고건수를 확인합니다.")

st.subheader("9) 최신 월 기준 인구 1만 명당 신고건수 TOP10")

latest_year = df["년도"].max()
latest_month = df[df["년도"] == latest_year]["월"].max()

latest_df = df[
    (df["년도"] == latest_year) &
    (df["월"] == latest_month)
].copy()

density_top10 = latest_df.sort_values("인구1만명당신고건수", ascending=False).head(10)

fig10 = px.bar(
    density_top10,
    x="자치구",
    y="인구1만명당신고건수",
    title=f"{latest_year}년 {latest_month}월 인구 1만 명당 신고건수 TOP10"
)

st.plotly_chart(fig10, use_container_width=True)

st.info(
    "인사이트: 단순 신고건수는 인구가 많은 자치구에 유리하게 높게 나타날 수 있습니다. "
    "인구 1만 명당 신고건수를 보면 인구 규모를 고려한 체감 불편 밀도를 비교할 수 있습니다."
)

st.subheader("10) 단순 신고건수 순위 vs 인구보정 신고밀도 순위")

compare_rank = latest_df.copy()
compare_rank["단순신고순위"] = compare_rank["신고건수"].rank(method="min", ascending=False).astype(int)
compare_rank["인구보정순위"] = compare_rank["인구1만명당신고건수"].rank(method="min", ascending=False).astype(int)
compare_rank["순위차이"] = compare_rank["단순신고순위"] - compare_rank["인구보정순위"]

st.dataframe(
    compare_rank[
        [
            "자치구",
            "신고건수",
            "인구수",
            "인구1만명당신고건수",
            "단순신고순위",
            "인구보정순위",
            "순위차이",
            "인구보정위험등급",
            "인구보정해석유형",
        ]
    ].sort_values("인구보정순위"),
    use_container_width=True
)

st.info(
    "순위차이가 크면 단순 신고건수 기준 해석과 인구보정 기준 해석이 달라질 수 있음을 의미합니다."
)