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

# -----------------------------------------------
# 자치구별 상세 조회 (상단)
# -----------------------------------------------
st.subheader("자치구별 상세 조회")

selected_gu = st.selectbox("자치구를 선택하세요", sorted(df["자치구"].unique()))

gu_df = df[df["자치구"] == selected_gu].sort_values("연월")

fig_gu = px.line(
    gu_df,
    x="연월",
    y="신고건수",
    markers=True,
    title=f"{selected_gu} 월별 불편신고건수 추이",
)
st.plotly_chart(fig_gu, use_container_width=True)

st.divider()

# -----------------------------------------------
# 1) 자치구별 총 신고건수 TOP10
# -----------------------------------------------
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
    title="자치구별 총 불편신고건수 TOP10",
    color="신고건수",
    color_continuous_scale="Reds",
)
fig1.update_layout(coloraxis_showscale=False)
st.plotly_chart(fig1, use_container_width=True)

top_gu_name = gu_total.iloc[0]["자치구"]
top_gu_val = int(gu_total.iloc[0]["신고건수"])
st.info(
    f"**그래서 무엇?** 누적 신고건수는 특정 자치구에 집중됩니다. "
    f"**{top_gu_name}**이 총 **{top_gu_val:,}건**으로 가장 많으며, "
    f"불편신고가 균등하게 분포하지 않고 고신고 지역이 따로 존재함을 보여줍니다."
)

# -----------------------------------------------
# 2) 월별 전체 신고건수 추이
# -----------------------------------------------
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
    title="월별 서울 전체 불편신고건수 추이",
)
st.plotly_chart(fig2, use_container_width=True)

st.info(
    "**그래서 무엇?** 월별 추이를 보면 특정 시기에 신고가 증가하거나 감소하는 계절성 패턴이 나타납니다. "
    "이 패턴은 시계열 예측 모델에서 월(月) 특성이 중요한 입력 변수임을 뒷받침합니다."
)

st.divider()

# -----------------------------------------------
# 분야별 신고 현황 분석
# -----------------------------------------------
st.header("분야별 신고 현황 분석")
st.write("서울 전체 기준으로 어떤 불편 유형이 가장 많이 신고되었는지 확인합니다.")

category_df = load_category_data()
category_long = load_category_long_data()

st.subheader("4) 전체 기간 분야별 총 신고건수")

category_total = (
    category_long.groupby("신고분야", as_index=False)["신고건수"]
    .sum()
    .sort_values("신고건수", ascending=False)
)

fig4 = px.bar(
    category_total,
    x="신고분야",
    y="신고건수",
    title="전체 기간 분야별 신고건수",
    color="신고건수",
    color_continuous_scale="Blues",
)
fig4.update_layout(xaxis_tickangle=-30, coloraxis_showscale=False)
st.plotly_chart(fig4, use_container_width=True)

top_cat = category_total.iloc[0]
st.info(
    f"**그래서 무엇?** 전체 기간 동안 **{top_cat['신고분야']}** 분야 신고가 "
    f"**{int(top_cat['신고건수']):,}건**으로 가장 많습니다. "
    f"서울 시민들이 가장 많이 불편을 느끼는 생활 영역을 확인할 수 있습니다."
)

st.divider()

# -----------------------------------------------
# 인구 보정 불편 밀도 분석
# -----------------------------------------------
st.header("인구 보정 불편 밀도 분석")
st.write("등록인구 데이터를 결합해 단순 신고건수가 아닌 인구 1만 명당 신고건수를 확인합니다.")

latest_year = df["년도"].max()
latest_month = df[df["년도"] == latest_year]["월"].max()

latest_df = df[
    (df["년도"] == latest_year) &
    (df["월"] == latest_month)
].copy()

st.subheader("5) 최신 월 기준 인구 1만 명당 신고건수 TOP10")

density_top10 = latest_df.sort_values("인구1만명당신고건수", ascending=False).head(10)

fig5 = px.bar(
    density_top10,
    x="자치구",
    y="인구1만명당신고건수",
    title=f"{latest_year}년 {latest_month}월 인구 1만 명당 신고건수 TOP10",
    color="인구1만명당신고건수",
    color_continuous_scale="Oranges",
)
fig5.update_layout(coloraxis_showscale=False)
st.plotly_chart(fig5, use_container_width=True)

st.info(
    "**그래서 무엇?** 단순 신고건수는 인구가 많은 자치구에서 높게 나타날 수 있습니다. "
    "인구 1만 명당 신고건수를 보면 인구 규모를 제거한 체감 불편 밀도를 비교할 수 있습니다."
)
