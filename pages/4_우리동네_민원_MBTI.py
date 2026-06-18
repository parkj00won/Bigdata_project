import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data, load_population_data
from src.features import add_features, add_population_features


st.set_page_config(
    page_title="우리 동네 민원 MBTI",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 우리 동네 민원 MBTI")
st.write(
    "자치구별 불편신고 패턴을 바탕으로 우리 동네의 민원 성향을 유형화합니다."
)

df = add_features(load_data())
population_df = load_population_data()
df = df.merge(population_df, on="자치구", how="left")
df = add_population_features(df)

# -----------------------------
# 자치구별 프로필 생성
# -----------------------------
profile = (
    df.groupby("자치구")
    .agg(
        누적신고건수=("신고건수", "sum"),
        월평균신고건수=("신고건수", "mean"),
        평균인구1만명당신고건수=("인구1만명당신고건수", "mean"),
        월최대신고건수=("신고건수", "max"),
        월별표준편차=("신고건수", "std"),
        관리우선등장횟수=("관리우선지역", "sum"),
        고위험등장횟수=("불편위험등급", lambda x: (x == "높음").sum()),
    )
    .reset_index()
)

profile["월별표준편차"] = profile["월별표준편차"].fillna(0)
profile["변동성지수"] = (
    profile["월별표준편차"] / profile["월평균신고건수"] * 100
).replace([float("inf"), -float("inf")], 0).fillna(0).round(1)

profile["최대평균비율"] = (
    profile["월최대신고건수"] / profile["월평균신고건수"]
).replace([float("inf"), -float("inf")], 0).fillna(0).round(2)

# -----------------------------
# MBTI 분류 기준값
# -----------------------------
avg_q70 = profile["월평균신고건수"].quantile(0.7)
avg_q30 = profile["월평균신고건수"].quantile(0.3)
vol_q70 = profile["변동성지수"].quantile(0.7)
vol_q80 = profile["변동성지수"].quantile(0.8)
vol_q50 = profile["변동성지수"].quantile(0.5)
total_q70 = profile["누적신고건수"].quantile(0.7)
priority_q70 = profile["관리우선등장횟수"].quantile(0.7)
priority_q30 = profile["관리우선등장횟수"].quantile(0.3)
max_ratio_q70 = profile["최대평균비율"].quantile(0.7)


def get_mbti_type(row):
    if (
        row["월평균신고건수"] <= avg_q30
        and row["변동성지수"] <= vol_q50
        and row["관리우선등장횟수"] <= priority_q30
    ):
        return "🌿 평화 유지형"
    elif row["변동성지수"] >= vol_q80:
        return "🎢 롤러코스터형"
    elif (
        row["월평균신고건수"] >= avg_q70
        and row["변동성지수"] <= vol_q50
    ):
        return "🚨 상시관리 필요형"
    elif (
        row["누적신고건수"] >= total_q70
        and row["관리우선등장횟수"] >= priority_q70
    ):
        return "🔥 핫플 스트레스형"
    elif (
        row["변동성지수"] >= vol_q70
        or row["최대평균비율"] >= max_ratio_q70
    ):
        return "📈 급등주의형"
    else:
        return "🟡 무난하지만 체크 필요형"


def get_type_description(mbti_type):
    descriptions = {
        "🌿 평화 유지형": {
            "summary": "신고 집중도와 변동성이 모두 낮은 안정형 동네입니다.",
            "detail": "전체 기간 동안 신고건수가 상대적으로 낮고, 특정 월에 크게 튀는 패턴도 적은 편입니다. 생활권으로 볼 때 비교적 안정적인 지역으로 해석할 수 있습니다.",
            "checklist": [
                "그래도 계약 전 집 주변 쓰레기 배출 장소를 확인하세요.",
                "출퇴근 시간대 교통 흐름을 한 번 확인하세요.",
                "밤 시간대 주변 소음은 직접 방문해서 확인하는 것이 좋습니다.",
            ],
        },
        "🎢 롤러코스터형": {
            "summary": "월별 신고 편차가 큰 변동성 높은 동네입니다.",
            "detail": "평균만 보면 무난해 보여도 특정 월에는 신고가 크게 늘어날 수 있습니다. 계절이나 특정 시기별 생활 불편 차이가 클 수 있습니다.",
            "checklist": [
                "이사 예정 월의 과거 신고 패턴을 꼭 확인하세요.",
                "여름철이나 장마철처럼 특정 계절 이슈를 확인하세요.",
                "최근 몇 년간 신고가 급증한 월이 있었는지 확인하세요.",
            ],
        },
        "🚨 상시관리 필요형": {
            "summary": "특정 시기만이 아니라 꾸준히 신고가 많은 동네입니다.",
            "detail": "월별 변동성은 크지 않지만 평균 신고건수가 높은 편입니다. 일시적인 문제가 아니라 반복적인 생활 불편이 누적되는 지역일 수 있습니다.",
            "checklist": [
                "집 주변 도로, 청소, 주차 환경을 꼼꼼히 확인하세요.",
                "관리사무소나 부동산에 반복 민원 여부를 물어보세요.",
                "출퇴근 시간대와 주말 시간대 분위기를 모두 확인하세요.",
            ],
        },
        "🔥 핫플 스트레스형": {
            "summary": "신고가 많이 쌓이고 관리 우선지역으로 자주 등장하는 동네입니다.",
            "detail": "누적 신고건수와 관리우선지역 등장 횟수가 모두 높은 편입니다. 유동인구가 많거나 생활 불편이 반복적으로 발생하는 지역일 가능성이 있습니다.",
            "checklist": [
                "핫플 주변 원룸이라면 야간 소음과 인파를 확인하세요.",
                "차량 이용이 많다면 주차 가능 여부를 반드시 확인하세요.",
                "주말과 평일의 동네 분위기가 다른지 비교해보세요.",
            ],
        },
        "📈 급등주의형": {
            "summary": "평소보다 특정 시기에 신고가 확 늘어나는 동네입니다.",
            "detail": "평균 신고건수만으로는 위험이 잘 드러나지 않을 수 있습니다. 특정 월에 신고가 급증하는 패턴이 있어 이사 예정 시기를 함께 고려해야 합니다.",
            "checklist": [
                "이사 예정 월과 같은 달의 과거 데이터를 확인하세요.",
                "공사, 도로, 계절성 민원 가능성을 확인하세요.",
                "최근 월별 추이가 상승 중인지 확인하세요.",
            ],
        },
        "🟡 무난하지만 체크 필요형": {
            "summary": "극단적으로 높거나 낮지는 않은 중간형 동네입니다.",
            "detail": "전체적으로는 중간 수준이지만 월별 신고 추이나 특정 시기 주요 분야에 따라 체감 불편이 달라질 수 있습니다.",
            "checklist": [
                "선택한 월의 위험등급을 함께 확인하세요.",
                "집 주변 생활 편의시설과 소음 환경을 직접 확인하세요.",
                "최근 1~2년 신고 추이가 증가세인지 확인하세요.",
            ],
        },
    }
    return descriptions[mbti_type]


profile["민원MBTI"] = profile.apply(get_mbti_type, axis=1)

# 레이더 차트용 정규화 (0~100)
def normalize_col(series):
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series([50.0] * len(series), index=series.index)
    return ((series - mn) / (mx - mn) * 100).round(1)

RADAR_COLS = ["누적신고건수", "변동성지수", "평균인구1만명당신고건수", "고위험등장횟수"]
for col in RADAR_COLS:
    profile[f"{col}_norm"] = normalize_col(profile[col])

# 유형별 색상
TYPE_COLORS = {
    "🌿 평화 유지형":       "#27ae60",
    "🎢 롤러코스터형":       "#e67e22",
    "🚨 상시관리 필요형":    "#c0392b",
    "🔥 핫플 스트레스형":    "#e74c3c",
    "📈 급등주의형":         "#f39c12",
    "🟡 무난하지만 체크 필요형": "#c8a800",
}

# -----------------------------
# 사용자 선택
# -----------------------------
selected_gu = st.selectbox("우리 동네를 선택하세요", sorted(profile["자치구"].unique()))

selected_profile = profile[profile["자치구"] == selected_gu].iloc[0]
selected_type = selected_profile["민원MBTI"]
type_info = get_type_description(selected_type)
type_color = TYPE_COLORS.get(selected_type, "#888888")
gu_df = df[df["자치구"] == selected_gu].sort_values("연월")

st.divider()

# -----------------------------
# MBTI 결과 카드
# -----------------------------
st.subheader(f"🔎 {selected_gu} 민원 MBTI 결과")

st.markdown(
    f"""
    <div style="
        padding: 30px;
        border-radius: 24px;
        background: linear-gradient(135deg, {type_color}25 0%, {type_color}0d 100%);
        border: 2px solid {type_color}66;
        margin-bottom: 24px;
    ">
        <div style="font-size: 36px; font-weight: 900; margin-bottom: 10px; color: {type_color};">
            {selected_type}
        </div>
        <div style="font-size: 17px; color: #333; line-height: 1.9;">
            {type_info["summary"]}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 4가지 핵심 지표
c1, c2, c3, c4 = st.columns(4)
c1.metric("누적 신고건수",          f"{int(selected_profile['누적신고건수']):,}건")
c2.metric("변동성 지수",            f"{selected_profile['변동성지수']}점")
c3.metric("월평균 신고건수 (인구보정)", f"{selected_profile['평균인구1만명당신고건수']:.2f}건/만명")
c4.metric("고위험 등장 횟수",        f"{int(selected_profile['고위험등장횟수'])}회")

# -----------------------------
# 레이더 차트 (vs 서울 평균)
# -----------------------------
RADAR_LABELS = ["누적 신고건수", "변동성 지수", "인구보정 월평균", "고위험 등장"]
NORM_COLS    = [f"{c}_norm" for c in RADAR_COLS]

sel_vals = [float(selected_profile[c]) for c in NORM_COLS]
avg_vals = [float(profile[c].mean())   for c in NORM_COLS]

radar_df = pd.DataFrame({
    "지표": RADAR_LABELS * 2,
    "값":   sel_vals + avg_vals,
    "구분": [selected_gu] * 4 + ["서울 평균"] * 4,
})

fig_radar = px.line_polar(
    radar_df,
    r="값",
    theta="지표",
    color="구분",
    line_close=True,
    range_r=[0, 100],
    title=f"{selected_gu} vs 서울 평균 비교",
    color_discrete_map={selected_gu: type_color, "서울 평균": "#aaaaaa"},
)
fig_radar.update_traces(fill="toself", opacity=0.45)
st.plotly_chart(fig_radar, use_container_width=True)
st.info(
    f"**그래서 무엇?** 4가지 지표를 0~100으로 정규화해 서울 평균과 비교합니다. "
    f"**{selected_gu}**가 서울 평균보다 축이 더 바깥으로 나온 항목은 상대적으로 높은 지표입니다."
)

# -----------------------------
# 해석 + 체크리스트
# -----------------------------
st.markdown("### 📝 해석")
st.write(type_info["detail"])
st.markdown(
    f"**{selected_gu}**는 전체 기간 동안 총 **{int(selected_profile['누적신고건수']):,}건**의 불편신고가 있었고, "
    f"인구 1만 명당 월평균 **{selected_profile['평균인구1만명당신고건수']:.2f}건**이 신고되었습니다. "
    f"고위험 등급이 등장한 횟수는 **{int(selected_profile['고위험등장횟수'])}회**입니다."
)

st.markdown("### ✅ 생활 체크리스트")
for item in type_info["checklist"]:
    st.write(f"- {item}")

st.divider()

# -----------------------------
# 월별 신고건수 추이
# -----------------------------
st.subheader(f"📈 {selected_gu} 월별 신고건수 추이")

fig_line = px.line(
    gu_df,
    x="연월",
    y="신고건수",
    markers=True,
    title=f"{selected_gu} 월별 불편신고건수 추이",
)
fig_line.update_traces(line_color=type_color, marker_color=type_color)
st.plotly_chart(fig_line, use_container_width=True)
st.info(
    "특정 시점에 신고건수가 크게 상승한다면 해당 자치구는 특정 계절이나 시기에 생활 불편이 커질 가능성이 있습니다."
)

# -----------------------------
# MBTI 유형 분포
# -----------------------------
st.subheader("🧩 서울 자치구 민원 MBTI 분포")

type_count = profile["민원MBTI"].value_counts().reset_index()
type_count.columns = ["민원MBTI", "자치구 수"]

fig_bar = px.bar(
    type_count,
    x="민원MBTI",
    y="자치구 수",
    color="민원MBTI",
    color_discrete_map=TYPE_COLORS,
    text="자치구 수",
    title="서울 자치구 민원 MBTI 유형 분포",
)
fig_bar.update_traces(textposition="outside")
fig_bar.update_layout(showlegend=False, xaxis_tickangle=-15)
st.plotly_chart(fig_bar, use_container_width=True)
st.info("**그래서 무엇?** 서울 25개 자치구가 어떤 유형에 얼마나 분포하는지 확인합니다.")

# -----------------------------
# 다른 자치구와 비교
# -----------------------------
st.subheader("🏙️ 다른 자치구와 비교")

compare_df = (
    profile[[
        "자치구", "민원MBTI",
        "누적신고건수", "변동성지수",
        "평균인구1만명당신고건수", "고위험등장횟수",
    ]]
    .sort_values("누적신고건수", ascending=False)
    .rename(columns={
        "누적신고건수":           "누적 신고건수",
        "변동성지수":             "변동성 지수",
        "평균인구1만명당신고건수": "인구보정 월평균(건/만명)",
        "고위험등장횟수":         "고위험 등장(회)",
    })
)
st.dataframe(compare_df, use_container_width=True)

st.divider()

st.caption(
    "주의: 이 서비스는 자치구별 신고건수 패턴을 바탕으로 한 유형화 서비스입니다. "
    "자치구별 민원 분야를 직접 예측하는 것은 아니며, 실제 불편 정도는 유동인구, 신고 참여도, 행정 홍보 수준 등에 영향을 받을 수 있습니다."
)
