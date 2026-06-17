import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 혹시 모를 쉼표 문자열 재처리
    df["신고건수"] = (
        df["신고건수"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["신고건수"] = pd.to_numeric(df["신고건수"], errors="coerce").fillna(0).astype(int)

    def get_season(month):
        if month in [3, 4, 5]:
            return "봄"
        elif month in [6, 7, 8]:
            return "여름"
        elif month in [9, 10, 11]:
            return "가을"
        else:
            return "겨울"

    df["계절"] = df["월"].apply(get_season)
    df["분기"] = ((df["월"] - 1) // 3 + 1).astype(int)

    max_count = df["신고건수"].max()
    if max_count == 0:
        df["신고집중도점수"] = 0
    else:
        df["신고집중도점수"] = (df["신고건수"] / max_count * 100).round(1)

    q_low = df["신고건수"].quantile(0.3)
    q_high = df["신고건수"].quantile(0.7)

    def get_risk_level(x):
        if x >= q_high:
            return "높음"
        elif x <= q_low:
            return "낮음"
        else:
            return "보통"

    df["불편위험등급"] = df["신고건수"].apply(get_risk_level)

    df["월별자치구순위"] = (
        df.groupby(["년도", "월"])["신고건수"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    monthly_avg = df.groupby(["년도", "월"])["신고건수"].transform("mean")
    df["월평균대비비율"] = (df["신고건수"] / monthly_avg * 100).round(1)

    df["관리우선지역"] = (df["월별자치구순위"] <= 5).astype(int)

    return df

def add_population_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "인구수" not in df.columns:
        return df

    df["인구수"] = pd.to_numeric(df["인구수"], errors="coerce")

    df["인구1만명당신고건수"] = 0.0

    valid = df["인구수"] > 0

    df.loc[valid, "인구1만명당신고건수"] = (
        df.loc[valid, "신고건수"] / df.loc[valid, "인구수"] * 10000
    ).round(2)

    max_density = df["인구1만명당신고건수"].max()

    if max_density == 0:
        df["인구보정신고집중도"] = 0
    else:
        df["인구보정신고집중도"] = (
            df["인구1만명당신고건수"] / max_density * 100
        ).round(1)

    q_low = df["인구1만명당신고건수"].quantile(0.3)
    q_high = df["인구1만명당신고건수"].quantile(0.7)

    def get_density_risk(x):
        if x >= q_high:
            return "높음"
        elif x <= q_low:
            return "낮음"
        else:
            return "보통"

    df["인구보정위험등급"] = df["인구1만명당신고건수"].apply(get_density_risk)

    def compare_risk(row):
        raw_risk = row.get("불편위험등급", "보통")
        density_risk = row.get("인구보정위험등급", "보통")

        if raw_risk == "높음" and density_risk == "높음":
            return "총량·밀도 모두 높음"
        elif raw_risk == "높음" and density_risk != "높음":
            return "인구 규모 영향형"
        elif raw_risk != "높음" and density_risk == "높음":
            return "체감 밀도 주의형"
        elif raw_risk == "낮음" and density_risk == "낮음":
            return "안정형"
        else:
            return "중간형"

    df["인구보정해석유형"] = df.apply(compare_risk, axis=1)

    return df