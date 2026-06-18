import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from src.data_loader import load_data, load_population_data
from src.features import add_features, add_population_features

st.title("3. 모델/서비스")
st.write("연도, 월, 자치구를 입력하면 불편신고 위험등급을 예측합니다.")

df = add_features(load_data())
population_df = load_population_data()
df = df.merge(population_df, on="자치구", how="left")
df = add_population_features(df)


@st.cache_resource
def train_model(data):
    X = data[["년도", "월", "자치구", "계절", "분기"]]
    y = data["신고건수"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["자치구", "계절"]),
            ("num", "passthrough", ["년도", "월", "분기"]),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=200, random_state=42)),
        ]
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    model_mae = mean_absolute_error(y_test, preds)
    gu_mean = data.groupby("자치구")["신고건수"].mean()
    baseline_preds = X_test["자치구"].map(gu_mean).fillna(data["신고건수"].mean()).values
    baseline_mae = mean_absolute_error(y_test, baseline_preds)
    improvement = (baseline_mae - model_mae) / baseline_mae * 100

    # 위험등급 일치율: 학습 데이터 기준 임계값으로 분류
    q_low_tr  = y_train.quantile(0.3)
    q_high_tr = y_train.quantile(0.7)

    def to_risk(x):
        if x >= q_high_tr:
            return "높음"
        elif x <= q_low_tr:
            return "낮음"
        return "보통"

    actual_risk = [to_risk(v) for v in y_test.values]
    pred_risk   = [to_risk(max(0, round(p))) for p in preds]
    accuracy    = sum(a == p for a, p in zip(actual_risk, pred_risk)) / len(actual_risk) * 100

    return pipeline, {"mae": model_mae, "improvement": improvement, "accuracy": accuracy}


model, metrics = train_model(df)

q_low = df["신고건수"].quantile(0.3)
q_high = df["신고건수"].quantile(0.7)
max_count = df["신고건수"].max()
risk_color = {"높음": "#E05C2A", "보통": "#F5A623", "낮음": "#4CAF50"}


def get_season(month):
    if month in [3, 4, 5]:
        return "봄"
    elif month in [6, 7, 8]:
        return "여름"
    elif month in [9, 10, 11]:
        return "가을"
    else:
        return "겨울"


def classify_risk(count):
    if count >= q_high:
        return "높음"
    elif count <= q_low:
        return "낮음"
    return "보통"


# =========================================================
# 1. 모델 성능 (항상 맨 위 — 사용자 입력과 무관한 정적 지표)
# =========================================================
st.subheader("모델 성능")
col1, col2, col3 = st.columns(3)
col1.metric("위험등급 예측 정확도", f"{metrics['accuracy']:.1f}%")
col2.metric("단순 평균 대비 개선율", f"{metrics['improvement']:.1f}%")
col3.metric("MAE (평균 오차)", f"{metrics['mae']:.0f}건")
st.caption(
    "검증 기준: 전체 데이터 80/20 랜덤 분할. "
    "이 서비스는 정확한 신고건수 하나를 맞히는 것보다 위험 수준(낮음·보통·높음)을 올바르게 분류하는 것이 목적입니다."
)
st.caption(
    "위험등급 예측 정확도: 실제 등급과 예측 등급이 일치하는 비율 | "
    "개선율: 자치구별 과거 평균 예측 대비 오차 감소율 | "
    "MAE: 예측값과 실제값의 평균 오차(자치구 간 신고건수 편차가 크기 때문에 절대값이 크게 보일 수 있습니다)"
)

st.divider()

# =========================================================
# 2. 사용자 입력
# =========================================================
st.subheader("서울 불편지도 서비스")

selected_year = st.selectbox("연도 선택", sorted(df["년도"].unique(), reverse=True))
selected_month = st.selectbox("월 선택", list(range(1, 13)))
selected_gu = st.selectbox("자치구 선택", sorted(df["자치구"].unique()))

# 선택값으로 예측 계산
input_df = pd.DataFrame([{
    "년도": selected_year, "월": selected_month, "자치구": selected_gu,
    "계절": get_season(selected_month), "분기": ((selected_month - 1) // 3 + 1),
}])
pred_count = max(0, round(model.predict(input_df)[0]))
score = round(pred_count / max_count * 100, 1)
risk = classify_risk(pred_count)

st.divider()

# =========================================================
# 3. 예측 결과 & 해석
# =========================================================
st.subheader("예측 결과")

c1, c2, c3 = st.columns(3)
c1.metric("예상 신고건수", f"{pred_count:,}건")
c2.metric("신고 집중도 점수", f"{score}점")
c3.metric("불편 위험등급", risk)

selected_pop = population_df[population_df["자치구"] == selected_gu]
if not selected_pop.empty:
    pop_value = int(selected_pop.iloc[0]["인구수"])
    pop_period = selected_pop.iloc[0]["인구기준시점"]
    pred_density = round(pred_count / pop_value * 10000, 2)
    density_q_low = df["인구1만명당신고건수"].quantile(0.3)
    density_q_high = df["인구1만명당신고건수"].quantile(0.7)
    if pred_density >= density_q_high:
        density_risk = "높음"
    elif pred_density <= density_q_low:
        density_risk = "낮음"
    else:
        density_risk = "보통"

    st.subheader("인구 보정 불편 밀도")
    p1, p2, p3 = st.columns(3)
    p1.metric("등록인구", f"{pop_value:,}명")
    p2.metric("인구 1만 명당 예상 신고건수", f"{pred_density}건")
    p3.metric("인구보정 위험등급", density_risk)
    st.caption(f"등록인구 기준 시점: {pop_period}")

    if risk == "높음" and density_risk == "높음":
        st.error("이 지역은 절대 신고건수와 인구 대비 신고밀도가 모두 높은 편입니다.")
    elif risk == "높음":
        st.warning("절대 신고건수는 높지만 인구 규모를 고려하면 체감 불편 밀도는 상대적으로 낮아질 수 있습니다.")
    elif density_risk == "높음":
        st.warning("절대 신고건수는 아주 높지 않아도 인구 대비 신고밀도는 높은 편입니다.")
    else:
        st.success("절대 신고건수와 인구 대비 신고밀도 모두 상대적으로 높지 않은 편입니다.")
else:
    st.info("선택한 자치구의 인구 데이터가 없어 인구보정 지표를 계산할 수 없습니다.")

if risk == "높음":
    st.error("관리 우선지역 가능성이 높습니다. 반복 신고가 발생할 가능성이 높은 지역입니다.")
elif risk == "보통":
    st.warning("보통 수준의 신고 위험지역입니다. 월별 변화 추이를 함께 확인할 필요가 있습니다.")
else:
    st.success("상대적으로 신고 위험이 낮은 지역입니다.")

st.subheader("해석")
st.write(
    f"{selected_year}년 {selected_month}월 **{selected_gu}**의 예상 불편신고건수는 "
    f"약 **{pred_count:,}건**이며, 신고 집중도 점수는 **{score}점**입니다. "
    f"위험등급은 **'{risk}'** 으로 분류되었습니다."
)

st.divider()

# =========================================================
# 4. 전체 자치구 비교 차트
# =========================================================
st.subheader(f"{selected_year}년 {selected_month}월 전체 자치구 예측 비교")

all_gu_df = pd.DataFrame([{
    "년도": selected_year, "월": selected_month, "자치구": gu,
    "계절": get_season(selected_month), "분기": ((selected_month - 1) // 3 + 1),
} for gu in sorted(df["자치구"].unique())])

all_preds = model.predict(all_gu_df)
all_gu_df["예측 신고건수"] = [max(0, round(p)) for p in all_preds]
all_gu_df["위험등급"] = all_gu_df["예측 신고건수"].apply(classify_risk)

pred_table = (
    all_gu_df[["자치구", "예측 신고건수", "위험등급"]]
    .sort_values("예측 신고건수", ascending=True)
    .reset_index(drop=True)
)

fig_bar = px.bar(
    pred_table,
    x="예측 신고건수",
    y="자치구",
    orientation="h",
    color="위험등급",
    color_discrete_map=risk_color,
    text="예측 신고건수",
    title=f"{selected_year}년 {selected_month}월 자치구별 예측 신고건수",
)
fig_bar.update_traces(textposition="outside")
fig_bar.update_layout(height=700, legend_title_text="위험등급")
st.plotly_chart(fig_bar, use_container_width=True)
st.info(
    f"**그래서 무엇?** 빨간색(높음)·주황색(보통)·초록색(낮음)은 위험등급입니다. "
    f"선택한 **{selected_gu}**는 예측 **{pred_count:,}건**으로 위험등급 **{risk}**입니다."
)

fig_pie = px.pie(
    pred_table["위험등급"].value_counts().reset_index().rename(columns={"위험등급": "위험등급", "count": "자치구 수"}),
    names="위험등급",
    values="자치구 수",
    color="위험등급",
    color_discrete_map=risk_color,
    title=f"{selected_year}년 {selected_month}월 위험등급별 자치구 분포",
)
st.plotly_chart(fig_pie, use_container_width=True)
st.info("**그래서 무엇?** 선택한 시기에 25개 자치구 중 위험등급별로 몇 곳이 해당되는지 한눈에 확인합니다.")

