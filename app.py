import streamlit as st
import pandas as pd

from src.data_loader import load_data, load_category_data
from src.features import add_features


st.set_page_config(
    page_title="서울 불편진단소",
    page_icon="🗺️",
    layout="wide"
)

# -----------------------------
# CSS
# -----------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .sub-title {
        font-size: 18px;
        color: #555;
        margin-bottom: 28px;
        line-height: 1.6;
    }

    .hero-box {
        padding: 28px;
        border-radius: 22px;
        background: linear-gradient(135deg, #f5f7ff 0%, #eef7f3 100%);
        border: 1px solid #e6e8ef;
        margin-bottom: 26px;
    }

    .section-card {
        padding: 22px;
        border-radius: 18px;
        background-color: #ffffff;
        border: 1px solid #eeeeee;
        box-shadow: 0px 4px 14px rgba(0,0,0,0.04);
        height: 100%;
    }

    .card-title {
        font-size: 20px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .card-text {
        font-size: 15px;
        color: #555;
        line-height: 1.6;
    }

    .tag {
        display: inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        background-color: #f1f3f5;
        color: #333;
        font-size: 13px;
        margin-right: 6px;
        margin-bottom: 6px;
    }

    .notice-box {
        padding: 18px;
        border-radius: 16px;
        background-color: #fff8e6;
        border: 1px solid #ffe2a8;
        line-height: 1.7;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Load data
# -----------------------------
df = add_features(load_data())
category_df = load_category_data()

total_complaints = int(df["신고건수"].sum())
gu_count = df["자치구"].nunique()
month_count = df[["년도", "월"]].drop_duplicates().shape[0]
latest_year = int(df["년도"].max())
latest_month = int(df[df["년도"] == latest_year]["월"].max())

latest_df = df[(df["년도"] == latest_year) & (df["월"] == latest_month)]
latest_top_gu = (
    latest_df.sort_values("신고건수", ascending=False)
    .iloc[0]["자치구"]
)

latest_category = category_df[
    (category_df["년도"] == latest_year) &
    (category_df["월"] == latest_month)
]

if not latest_category.empty:
    latest_main_category = latest_category.iloc[0]["주요신고분야"]
else:
    latest_main_category = "데이터 없음"

# -----------------------------
# Hero
# -----------------------------
st.markdown(
    """
    <div class="hero-box">
        <div class="main-title">🗺️ 서울 불편진단소</div>
        <div class="sub-title">
            서울시 스마트 불편신고 데이터를 기반으로<br>
            자치구별 민원 집중도와 월별 주요 불편 유형을 분석하는 도시 불편 진단 서비스입니다.
        </div>
        <span class="tag">#민원데이터</span>
        <span class="tag">#자치구분석</span>
        <span class="tag">#불편위험등급</span>
        <span class="tag">#Streamlit MVP</span>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# KPI
# -----------------------------
st.subheader("📌 데이터 요약")

k1, k2, k3, k4 = st.columns(4)

k1.metric("총 신고건수", f"{total_complaints:,}건")
k2.metric("분석 자치구", f"{gu_count}개")
k3.metric("분석 기간", f"{month_count}개월")
k4.metric("최신 데이터", f"{latest_year}년 {latest_month}월")

st.divider()

# -----------------------------
# Latest month summary
# -----------------------------
st.subheader("🔥 최신 월 불편 요약")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(
        f"""
        <div class="section-card">
            <div class="card-title">신고 최다 자치구</div>
            <div class="card-text">
                최신 월 기준 신고건수가 가장 많은 자치구는<br>
                <b>{latest_top_gu}</b>입니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c2:
    st.markdown(
        f"""
        <div class="section-card">
            <div class="card-title">주요 신고 분야</div>
            <div class="card-text">
                같은 시기 서울 전체에서 가장 두드러진 신고 분야는<br>
                <b>{latest_main_category}</b>입니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c3:
    high_count = int((latest_df["불편위험등급"] == "높음").sum())
    st.markdown(
        f"""
        <div class="section-card">
            <div class="card-title">고위험 자치구 수</div>
            <div class="card-text">
                최신 월 기준 불편위험등급이 높은 자치구는<br>
                <b>{high_count}개</b>입니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()

# -----------------------------
# Service guide
# -----------------------------
st.subheader("🧭 서비스 구성")

g1, g2, g3, g4 = st.columns(4)

with g1:
    st.markdown(
        """
        <div class="section-card">
            <div class="card-title">1. EDA</div>
            <div class="card-text">
                원본 데이터 구조, 결측치, 기초통계, 전처리 과정을 확인합니다.
                wide format 데이터를 long format으로 변환한 과정도 확인할 수 있습니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with g2:
    st.markdown(
        """
        <div class="section-card">
            <div class="card-title">2. 시각화</div>
            <div class="card-text">
                자치구별 신고건수 TOP10, 월별 추이,
                분야별 신고 현황, 인구 보정 신고밀도를 그래프로 확인합니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with g3:
    st.markdown(
        """
        <div class="section-card">
            <div class="card-title">3. 모델/서비스</div>
            <div class="card-text">
                사용자가 연도, 월, 자치구를 선택하면 예상 신고건수,
                신고집중도점수, 불편위험등급을 확인할 수 있습니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with g4:
    st.markdown(
        """
        <div class="section-card">
            <div class="card-title">4. 우리동네 민원 MBTI</div>
            <div class="card-text">
                자치구별 신고 패턴을 6가지 유형으로 분류해
                우리 동네의 민원 성격을 직관적으로 확인합니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()

# -----------------------------
# Problem definition
# -----------------------------
st.subheader("💡 문제 정의")

st.markdown(
    """
    <div class="notice-box">
    시민 불편은 서울 전역에 고르게 퍼지기보다 특정 지역과 특정 시기에 반복적으로 집중될 수 있습니다.
    본 프로젝트는 서울시 위치별 불편신고건수 데이터와 분야별 신고 현황 데이터를 활용해
    <b>어디서, 언제, 어떤 유형의 불편이 두드러지는지</b> 분석합니다.
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("")

st.markdown(
    """
    **핵심 질문**

    - 서울 시민의 불편신고는 특정 자치구에 집중되는가?
    - 월별 신고건수에는 시기적 패턴이 존재하는가?
    - 같은 시기 서울 전체에서 가장 많이 신고된 불편 분야는 무엇인가?
    - 신고건수를 위험등급으로 변환하면 관리 우선지역을 직관적으로 확인할 수 있는가?
    """
)

