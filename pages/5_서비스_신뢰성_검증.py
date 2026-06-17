import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

from src.data_loader import load_data
from src.features import add_features


st.set_page_config(
    page_title="서비스 신뢰성 검증",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 서비스 신뢰성 검증")
st.write(
    "모델 예측 결과와 민원 MBTI 유형화가 실제 데이터 패턴을 얼마나 잘 반영하는지 검증합니다."
)

df = add_features(load_data()).sort_values("연월").reset_index(drop=True)

# -----------------------------
# 1. 데이터 검증 요약
# -----------------------------
st.header("1. 데이터 검증 요약")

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
    f"월별 자치구 신고건수로 구성되어 있습니다. 원본 wide format 데이터를 long format으로 변환해 분석했습니다."
)

# -----------------------------
# 2. 시계열 기반 검증
# -----------------------------
st.header("2. 모델 성능 검증")

st.write(
    "단순 랜덤 분할이 아니라 최근 24개월을 테스트 데이터로 분리했습니다. "
    "과거 데이터로 학습한 뒤 최근 기간을 맞히는 방식이므로 실제 서비스 상황에 더 가깝습니다."
)

unique_months = sorted(df["연월"].dropna().unique())

if len(unique_months) < 36:
    st.warning("월별 데이터가 충분하지 않아 시계열 검증이 약할 수 있습니다.")

test_months = unique_months[-24:]
train_df = df[~df["연월"].isin(test_months)].copy()
test_df = df[df["연월"].isin(test_months)].copy()

X_train = train_df[["년도", "월", "자치구", "계절", "분기"]]
y_train = train_df["신고건수"]

X_test = test_df[["년도", "월", "자치구", "계절", "분기"]]
y_test = test_df["신고건수"]

categorical_features = ["자치구", "계절"]
numeric_features = ["년도", "월", "분기"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features),
    ]
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=2
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ]
)

pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
pred = np.maximum(pred, 0)

# baseline: 자치구별 과거 평균으로 예측
gu_mean = train_df.groupby("자치구")["신고건수"].mean()
global_mean = train_df["신고건수"].mean()

baseline_pred = X_test["자치구"].map(gu_mean).fillna(global_mean).values

model_mae = mean_absolute_error(y_test, pred)
baseline_mae = mean_absolute_error(y_test, baseline_pred)

model_rmse = np.sqrt(np.mean((y_test - pred) ** 2))
baseline_rmse = np.sqrt(np.mean((y_test - baseline_pred) ** 2))

model_r2 = r2_score(y_test, pred)
baseline_r2 = r2_score(y_test, baseline_pred)

improvement = (baseline_mae - model_mae) / baseline_mae * 100

m1, m2, m3, m4 = st.columns(4)

m1.metric("모델 MAE", f"{model_mae:.1f}건")
m2.metric("Baseline MAE", f"{baseline_mae:.1f}건")
m3.metric("MAE 개선율", f"{improvement:.1f}%")
m4.metric("모델 R²", f"{model_r2:.3f}")

st.caption(
    "MAE는 실제 신고건수와 예측 신고건수의 평균 오차입니다. "
    "Baseline은 자치구별 과거 평균 신고건수만으로 예측한 단순 기준 모델입니다."
)

if improvement > 0:
    st.success(
        f"RandomForest 모델은 단순 평균 baseline보다 MAE 기준 약 {improvement:.1f}% 개선되었습니다."
    )
else:
    st.warning(
        "현재 모델은 단순 평균 baseline보다 성능이 높지 않습니다. "
        "이 경우 예측 모델보다 규칙 기반 위험등급 서비스로 해석하는 것이 더 안전합니다."
    )

# -----------------------------
# 3. 예측값 vs 실제값
# -----------------------------
st.header("3. 예측값과 실제값 비교")

result_df = test_df[["년도", "월", "연월", "자치구", "신고건수"]].copy()
result_df["모델예측"] = pred.round(1)
result_df["기준모델예측"] = baseline_pred.round(1)
result_df["모델오차"] = (result_df["신고건수"] - result_df["모델예측"]).abs().round(1)

fig1 = px.scatter(
    result_df,
    x="신고건수",
    y="모델예측",
    color="자치구",
    hover_data=["년도", "월", "자치구", "모델오차"],
    title="실제 신고건수 vs 모델 예측 신고건수"
)

st.plotly_chart(fig1, use_container_width=True)

st.info(
    "점들이 대각선에 가까울수록 실제 신고건수와 예측 신고건수가 비슷하다는 뜻입니다. "
    "특정 자치구의 점이 크게 벗어난다면 해당 자치구는 예측이 어려운 변동성을 가진 지역일 수 있습니다."
)

# -----------------------------
# 4. 오차가 큰 자치구 확인
# -----------------------------
st.header("4. 예측 오차가 큰 자치구")

error_by_gu = (
    result_df.groupby("자치구", as_index=False)["모델오차"]
    .mean()
    .sort_values("모델오차", ascending=False)
)

fig2 = px.bar(
    error_by_gu.head(10),
    x="자치구",
    y="모델오차",
    title="최근 24개월 기준 평균 예측 오차 TOP10 자치구"
)

st.plotly_chart(fig2, use_container_width=True)

st.write(
    "예측 오차가 큰 자치구는 월별 신고 변동성이 크거나 최근 패턴이 과거와 달라졌을 가능성이 있습니다."
)

# -----------------------------
# 5. 위험등급 분류 신뢰도
# -----------------------------
st.header("5. 위험등급 분류 신뢰도")

q_low = train_df["신고건수"].quantile(0.3)
q_high = train_df["신고건수"].quantile(0.7)

def risk_level(x):
    if x >= q_high:
        return "높음"
    elif x <= q_low:
        return "낮음"
    else:
        return "보통"

result_df["실제위험등급"] = result_df["신고건수"].apply(risk_level)
result_df["예측위험등급"] = result_df["모델예측"].apply(risk_level)
result_df["위험등급일치"] = result_df["실제위험등급"] == result_df["예측위험등급"]

accuracy = result_df["위험등급일치"].mean() * 100

a1, a2, a3 = st.columns(3)
a1.metric("위험등급 일치율", f"{accuracy:.1f}%")
a2.metric("테스트 데이터 수", f"{len(result_df):,}건")
a3.metric("검증 기간", "최근 24개월")

confusion = pd.crosstab(
    result_df["실제위험등급"],
    result_df["예측위험등급"],
    rownames=["실제"],
    colnames=["예측"]
)

st.subheader("위험등급 혼동표")
st.dataframe(confusion, use_container_width=True)

st.info(
    "위험등급 일치율은 예측 신고건수를 낮음·보통·높음으로 변환했을 때 실제 등급과 얼마나 일치하는지 보여줍니다. "
    "본 서비스는 정확한 신고건수 하나를 맞히기보다 위험 수준을 직관적으로 안내하는 것을 목표로 합니다."
)

# -----------------------------
# 6. 민원 MBTI 유형 검증
# -----------------------------
st.header("6. 민원 MBTI 유형 검증")

st.write(
    "민원 MBTI가 임의의 이름 붙이기가 아니라 실제 자치구별 신고 패턴 차이를 반영하는지 확인합니다."
)

profile = (
    df.groupby("자치구")
    .agg(
        누적신고건수=("신고건수", "sum"),
        월평균신고건수=("신고건수", "mean"),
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

total_q70 = profile["누적신고건수"].quantile(0.7)
avg_q70 = profile["월평균신고건수"].quantile(0.7)
avg_q30 = profile["월평균신고건수"].quantile(0.3)
vol_q80 = profile["변동성지수"].quantile(0.8)
vol_q70 = profile["변동성지수"].quantile(0.7)
vol_q50 = profile["변동성지수"].quantile(0.5)
priority_q70 = profile["관리우선등장횟수"].quantile(0.7)
priority_q30 = profile["관리우선등장횟수"].quantile(0.3)
max_ratio_q70 = profile["최대평균비율"].quantile(0.7)

def get_mbti_type(row):
    if (
        row["월평균신고건수"] <= avg_q30
        and row["변동성지수"] <= vol_q50
        and row["관리우선등장횟수"] <= priority_q30
    ):
        return "평화 유지형"

    elif row["변동성지수"] >= vol_q80:
        return "롤러코스터형"

    elif (
        row["월평균신고건수"] >= avg_q70
        and row["변동성지수"] <= vol_q50
    ):
        return "상시관리 필요형"

    elif (
        row["누적신고건수"] >= total_q70
        and row["관리우선등장횟수"] >= priority_q70
    ):
        return "핫플 스트레스형"

    elif (
        row["변동성지수"] >= vol_q70
        or row["최대평균비율"] >= max_ratio_q70
    ):
        return "급등주의형"

    else:
        return "무난하지만 체크 필요형"

profile["민원MBTI"] = profile.apply(get_mbti_type, axis=1)

fig3 = px.scatter(
    profile,
    x="월평균신고건수",
    y="변동성지수",
    size="관리우선등장횟수",
    color="민원MBTI",
    hover_data=["자치구", "누적신고건수", "고위험등장횟수"],
    title="민원 MBTI 유형별 월평균 신고건수와 변동성"
)

st.plotly_chart(fig3, use_container_width=True)

type_summary = (
    profile.groupby("민원MBTI", as_index=False)
    .agg(
        자치구수=("자치구", "count"),
        평균_월평균신고건수=("월평균신고건수", "mean"),
        평균_변동성지수=("변동성지수", "mean"),
        평균_관리우선등장횟수=("관리우선등장횟수", "mean"),
        평균_고위험등장횟수=("고위험등장횟수", "mean"),
    )
)

st.subheader("MBTI 유형별 평균 지표")
st.dataframe(type_summary.round(1), use_container_width=True)

st.info(
    "유형별로 월평균 신고건수, 변동성, 관리우선 등장 횟수가 다르게 나타난다면 "
    "민원 MBTI가 실제 데이터 패턴 차이를 반영한다고 볼 수 있습니다."
)

# -----------------------------
# 7. 신뢰성 한계
# -----------------------------
st.header("7. 신뢰성 한계")

st.markdown(
    """
    - 본 모델은 신고건수의 패턴을 예측하는 모델이며, 실제 현장의 모든 불편 원인을 설명하지는 못합니다.
    - 신고건수는 실제 불편 정도뿐 아니라 유동인구, 신고 참여도, 행정 홍보 수준의 영향을 받을 수 있습니다.
    - 분야별 신고 현황은 서울 전체 월별 데이터이므로, 특정 자치구의 민원 분야라고 단정하지 않았습니다.
    - 향후 등록인구 데이터를 결합하면 인구 1만 명당 신고건수를 계산해 더 공정한 지역 비교가 가능합니다.
    """
)