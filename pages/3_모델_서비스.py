import streamlit as st
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from src.data_loader import (
    load_data,
    load_category_data,
    load_category_long_data,
    load_population_data,
)
from src.features import add_features, add_population_features

st.title("3. 모델/서비스")
st.write("연도, 월, 자치구를 입력하면 불편신고 위험등급을 예측합니다.")

df = add_features(load_data())

population_df = load_population_data()
df = df.merge(population_df, on="자치구", how="left")
df = add_population_features(df)

category_df = load_category_data()
category_long = load_category_long_data()

# -------------------------
# 모델 학습
# -------------------------
@st.cache_resource
def train_model(data):
    X = data[["년도", "월", "자치구", "계절", "분기"]]
    y = data["신고건수"]

    categorical_features = ["자치구", "계절"]
    numeric_features = ["년도", "월", "분기"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, preds),
        "r2": r2_score(y_test, preds)
    }

    return pipeline, metrics


model, metrics = train_model(df)

st.subheader("모델 성능")
col1, col2 = st.columns(2)
col1.metric("MAE", round(metrics["mae"], 2))
col2.metric("R²", round(metrics["r2"], 3))

st.caption("MAE는 실제 신고건수와 예측 신고건수의 평균 오차입니다.")

# -------------------------
# 사용자 입력
# -------------------------
st.subheader("서울 불편지도 서비스")

selected_year = st.selectbox("연도 선택", sorted(df["년도"].unique(), reverse=True))
selected_month = st.selectbox("월 선택", list(range(1, 13)))
selected_gu = st.selectbox("자치구 선택", sorted(df["자치구"].unique()))

def get_season(month):
    if month in [3, 4, 5]:
        return "봄"
    elif month in [6, 7, 8]:
        return "여름"
    elif month in [9, 10, 11]:
        return "가을"
    else:
        return "겨울"

input_df = pd.DataFrame([{
    "년도": selected_year,
    "월": selected_month,
    "자치구": selected_gu,
    "계절": get_season(selected_month),
    "분기": ((selected_month - 1) // 3 + 1)
}])

pred_count = model.predict(input_df)[0]
pred_count = max(0, round(pred_count))

# 기존 데이터 기준으로 위험등급 산출
q_low = df["신고건수"].quantile(0.3)
q_high = df["신고건수"].quantile(0.7)

if pred_count >= q_high:
    risk = "높음"
elif pred_count <= q_low:
    risk = "낮음"
else:
    risk = "보통"

max_count = df["신고건수"].max()
score = round(pred_count / max_count * 100, 1)

# 같은 연월 실제 데이터가 있으면 실제 순위도 보여주기
same_month = df[(df["년도"] == selected_year) & (df["월"] == selected_month)].copy()

st.subheader("예측 결과")

c1, c2, c3 = st.columns(3)
c1.metric("예상 신고건수", pred_count)
c2.metric("신고 집중도 점수", score)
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
    elif risk == "높음" and density_risk != "높음":
        st.warning("절대 신고건수는 높지만 인구 규모를 고려하면 체감 불편 밀도는 상대적으로 낮아질 수 있습니다.")
    elif risk != "높음" and density_risk == "높음":
        st.warning("절대 신고건수는 아주 높지 않아도 인구 대비 신고밀도는 높은 편입니다. 체감 불편에 주의할 필요가 있습니다.")
    else:
        st.success("절대 신고건수와 인구 대비 신고밀도 모두 상대적으로 높지 않은 편입니다.")
else:
    st.info("선택한 자치구의 인구 데이터가 없어 인구보정 지표를 계산할 수 없습니다.")

if risk == "높음":
    st.error("관리 우선지역 가능성이 높습니다. 반복 신고가 발생할 가능성이 높은 지역으로 볼 수 있습니다.")
elif risk == "보통":
    st.warning("보통 수준의 신고 위험지역입니다. 월별 변화 추이를 함께 확인할 필요가 있습니다.")
else:
    st.success("상대적으로 신고 위험이 낮은 지역입니다.")

st.subheader("해석")
st.write(
    f"{selected_year}년 {selected_month}월 {selected_gu}의 예상 불편신고건수는 "
    f"약 {pred_count}건이며, 신고 집중도 점수는 {score}점입니다. "
    f"위험등급은 '{risk}'으로 분류되었습니다."
)

st.divider()

st.subheader("같은 시기 서울 전체 주요 신고 분야")

selected_category_info = category_df[
    (category_df["년도"] == selected_year) &
    (category_df["월"] == selected_month)
]

selected_category_detail = category_long[
    (category_long["년도"] == selected_year) &
    (category_long["월"] == selected_month)
].sort_values("신고건수", ascending=False)

if selected_category_info.empty:
    st.info("선택한 연도와 월의 분야별 신고 데이터가 없습니다.")
else:
    info = selected_category_info.iloc[0]

    c4, c5, c6 = st.columns(3)
    c4.metric("서울 전체 신고 총합", int(info["총합계"]))
    c5.metric("주요 신고 분야", info["주요신고분야"])
    c6.metric("주요 분야 비중", f"{info['주요분야비중']}%")

    st.write(
        f"{selected_year}년 {selected_month}월 서울 전체에서 가장 많이 접수된 신고 분야는 "
        f"'{info['주요신고분야']}'입니다. "
        f"전체 신고 중 약 {info['주요분야비중']}%를 차지했습니다."
    )

    st.dataframe(
        selected_category_detail[["신고분야", "신고건수"]]
        .reset_index(drop=True)
    )

if not same_month.empty:
    same_month = same_month.sort_values("신고건수", ascending=False)
    st.subheader(f"{selected_year}년 {selected_month}월 실제 자치구별 신고건수 순위")
    st.dataframe(
        same_month[["자치구", "신고건수", "신고집중도점수", "불편위험등급", "월별자치구순위"]]
        .sort_values("월별자치구순위")
    )
else:
    st.info("선택한 연도·월의 실제 데이터가 없어 예측 결과만 표시합니다.")

if not selected_category_info.empty:
    st.markdown(
        f"""
        ### 종합 해석

        {selected_year}년 {selected_month}월 {selected_gu}의 불편 위험등급은 **{risk}**입니다.  
        같은 시기 서울 전체에서는 **{info['주요신고분야']}** 분야 신고가 가장 많았습니다.  
        따라서 선택한 자치구의 신고 위험도는 지역적 집중도 관점에서, 주요 신고 분야는 서울 전체의 월별 불편 유형 관점에서 함께 해석할 수 있습니다.
        """
    )