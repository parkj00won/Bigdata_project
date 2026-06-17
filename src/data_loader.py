import pandas as pd
import streamlit as st


@st.cache_data
def load_raw_data():
    path = "data/complaints.csv"

    try:
        df = pd.read_csv(path, encoding="cp949")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8-sig")

    df.columns = [str(c).strip() for c in df.columns]
    return df


@st.cache_data
def load_data():
    df = load_raw_data()

    id_cols = ["년도", "월"]
    gu_cols = [c for c in df.columns if c not in id_cols + ["타시도"]]

    long_df = df.melt(
        id_vars=id_cols,
        value_vars=gu_cols,
        var_name="자치구",
        value_name="신고건수"
    )

    long_df["년도"] = pd.to_numeric(long_df["년도"], errors="coerce")
    long_df["월"] = pd.to_numeric(long_df["월"], errors="coerce")

    # 핵심 수정: 1,240 같은 천 단위 쉼표 제거 후 숫자 변환
    long_df["신고건수"] = (
        long_df["신고건수"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    long_df["신고건수"] = pd.to_numeric(
        long_df["신고건수"],
        errors="coerce"
    ).fillna(0)

    long_df = long_df.dropna(subset=["년도", "월"])
    long_df["년도"] = long_df["년도"].astype(int)
    long_df["월"] = long_df["월"].astype(int)
    long_df["신고건수"] = long_df["신고건수"].astype(int)

    long_df["연월"] = pd.to_datetime(
        long_df["년도"].astype(str) + "-" + long_df["월"].astype(str) + "-01",
        errors="coerce"
    )

    return long_df

@st.cache_data
def load_category_raw_data():
    path = "data/complaint_categories.csv"

    try:
        df = pd.read_csv(path, encoding="cp949")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8-sig")

    df.columns = [str(c).strip() for c in df.columns]
    return df


@st.cache_data
def load_category_data():
    df = load_category_raw_data()

    id_cols = ["년도", "월"]
    category_cols = [c for c in df.columns if c not in id_cols]

    for col in category_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["년도"] = pd.to_numeric(df["년도"], errors="coerce").astype(int)
    df["월"] = pd.to_numeric(df["월"], errors="coerce").astype(int)

    df["연월"] = pd.to_datetime(
        df["년도"].astype(str) + "-" + df["월"].astype(str) + "-01",
        errors="coerce"
    )

    # 총합계를 제외한 실제 신고 분야 컬럼
    real_category_cols = [c for c in category_cols if c != "총합계"]

    # 해당 월의 주요 신고 분야
    df["주요신고분야"] = df[real_category_cols].idxmax(axis=1)
    df["주요분야신고건수"] = df[real_category_cols].max(axis=1)

    # 주요 분야 비중
    df["주요분야비중"] = (
        df["주요분야신고건수"] / df["총합계"] * 100
    ).replace([float("inf"), -float("inf")], 0).fillna(0).round(1)

    return df


@st.cache_data
def load_category_long_data():
    df = load_category_data()

    id_cols = ["년도", "월", "연월"]
    category_cols = [
        c for c in df.columns
        if c not in id_cols + ["총합계", "주요신고분야", "주요분야신고건수", "주요분야비중"]
    ]

    long_df = df.melt(
        id_vars=id_cols,
        value_vars=category_cols,
        var_name="신고분야",
        value_name="신고건수"
    )

    return long_df

@st.cache_data
def load_population_raw_data():
    path = "data/population.csv"

    try:
        df = pd.read_csv(path, encoding="cp949")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8-sig")

    df.columns = [str(c).strip() for c in df.columns]
    return df


@st.cache_data
def load_population_data():
    df = load_population_raw_data()

    # 인구수 컬럼 자동 탐색
    # 0행이 '계 (명)'이고 1행이 '소계'인 컬럼이 전체 등록인구 컬럼
    population_col = None

    for col in df.columns:
        first_row = str(df.loc[0, col]).strip()
        second_row = str(df.loc[1, col]).strip()

        if first_row == "계 (명)" and second_row == "소계":
            population_col = col
            break

    # 자동 탐색 실패 시 현재 확인된 컬럼 사용
    if population_col is None:
        population_col = "2026 1/4.1"

    pop_df = df.iloc[2:].copy()

    pop_df = pop_df.rename(columns={"동별(2)": "자치구"})
    pop_df["자치구"] = pop_df["자치구"].astype(str).str.strip()

    # 서울시 전체 '소계' 제외, 자치구만 사용
    pop_df = pop_df[pop_df["자치구"].str.endswith("구")]

    pop_df["인구수"] = (
        pop_df[population_col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    pop_df["인구수"] = pd.to_numeric(pop_df["인구수"], errors="coerce")

    기준시점 = str(population_col).split(".")[0].replace(" ", "년 ") + "분기"

    pop_df["인구기준시점"] = 기준시점

    return pop_df[["자치구", "인구수", "인구기준시점"]]