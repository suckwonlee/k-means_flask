
import pandas as pd


def calc_effective_humidity(humidity_series: pd.Series, r: float = 0.7) -> pd.Series:
    """기상청 실효습도를 단순화해 5일 가중 이동 평균으로 근사합니다."""
    weights = [r**i for i in range(5)]
    s = sum(weights)
    weights = [w / s for w in weights]

    def _apply(x):
        vals = list(x)
        vals_rev = vals[::-1]
        acc = 0.0
        for w, v in zip(weights, vals_rev):
            acc += w * v
        return acc

    eh = humidity_series.rolling(window=5, min_periods=1).apply(_apply, raw=False)
    return eh


def attach_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """기상청 특보 기준을 단순화한 조건으로 각 일자에 경보/주의보 수준 태그를 부여합니다."""
    df = df.copy()
    if "humidity" in df.columns:
        df["effective_humidity"] = calc_effective_humidity(df["humidity"])
    else:
        df["effective_humidity"] = 0.0

    alerts_list: list[list[str]] = []

    df = df.sort_values("date").reset_index(drop=True)

    for _, row in df.iterrows():
        day_alerts: list[str] = []

        feels = row.get("feelslikemax_c")
        if pd.notna(feels):
            if feels >= 35:
                day_alerts.append("폭염경보 수준")
            elif feels >= 33:
                day_alerts.append("폭염주의보 수준")

        tmin = row.get("tempmin_c")
        if pd.notna(tmin):
            if tmin <= -15:
                day_alerts.append("한파경보 수준")
            elif tmin <= -12:
                day_alerts.append("한파주의보 수준")

        pr = row.get("precip_mm", 0.0)
        if pr >= 180:
            day_alerts.append("호우경보 수준")
        elif pr >= 110:
            day_alerts.append("호우주의보 수준")

        snow = row.get("snow_cm", 0.0)
        if snow >= 20:
            day_alerts.append("대설경보 수준")
        elif snow >= 5:
            day_alerts.append("대설주의보 수준")

        wind = row.get("windspeed_kmh", 0.0)
        if wind >= 75.6:
            day_alerts.append("강풍경보 수준")
        elif wind >= 50.4:
            day_alerts.append("강풍주의보 수준")

        eh = row.get("effective_humidity", 0.0)
        if eh <= 25:
            day_alerts.append("건조경보 수준")
        elif eh <= 35:
            day_alerts.append("건조주의보 수준")

        alerts_list.append(day_alerts)

    df["alerts"] = alerts_list
    return df
