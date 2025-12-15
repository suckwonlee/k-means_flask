from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def _normalize_alerts_value(a) -> list:
    """alerts 컬럼 한 셀을 항상 '문자열 리스트'로 바꿔주는 유틸 함수"""
    if a is None:
        return []

    if isinstance(a, float) and pd.isna(a):
        return []

    if isinstance(a, str):
        text = a.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            inner = text.strip("[]")
            parts = [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
            return parts
        return [text]

    if isinstance(a, (list, tuple)):
        out: list[str] = []
        for x in a:
            if x is None:
                continue
            s = str(x).strip()
            if s:
                out.append(s)
        return out

    s = str(a).strip()
    return [s] if s else []


def count_alert_days(df: pd.DataFrame) -> Dict[str, int]:
    """특보 관련 일수를 세어 dict로 반환합니다."""
    if df is None or len(df) == 0 or "alerts" not in df.columns:
        return {
            "heat_days": 0,
            "cold_days": 0,
            "heavy_rain_days": 0,
            "dry_days": 0,
            "alert_days_total": 0,
        }

    series = df["alerts"]

    def has_keyword(alerts, keyword: str) -> bool:
        for x in _normalize_alerts_value(alerts):
            if isinstance(x, str) and keyword in x:
                return True
        return False

    heat_days = series.apply(lambda a: has_keyword(a, "폭염")).sum()
    cold_days = series.apply(lambda a: has_keyword(a, "한파")).sum()
    heavy_rain_days = series.apply(lambda a: has_keyword(a, "호우")).sum()
    dry_days = series.apply(lambda a: has_keyword(a, "건조")).sum()

    def has_any_alert(alerts) -> bool:
        for x in _normalize_alerts_value(alerts):
            if not isinstance(x, str):
                continue
            if "폭염" in x or "한파" in x or "호우" in x or "건조" in x:
                return True
        return False

    alert_days_total = series.apply(has_any_alert).sum()

    return {
        "heat_days": int(heat_days),
        "cold_days": int(cold_days),
        "heavy_rain_days": int(heavy_rain_days),
        "dry_days": int(dry_days),
        "alert_days_total": int(alert_days_total),
    }


def build_upload_summary(df_up: pd.DataFrame) -> Dict[str, Any]:
    """업로드 데이터만을 대상으로 기본 요약 통계를 계산합니다."""
    if df_up is None or len(df_up) == 0:
        raise ValueError("업로드 데이터가 비어 있습니다.")

    if "date" not in df_up.columns:
        raise ValueError("업로드 데이터에 'date' 컬럼이 없습니다.")

    df_sorted = df_up.sort_values("date")

    def mean_or_none(col: str):
        if col in df_up.columns:
            return float(df_up[col].mean())
        return None

    stats: Dict[str, Any] = {
        "total_days": int(len(df_up)),
        "start_date": df_sorted["date"].min(),
        "end_date": df_sorted["date"].max(),
        "tempmax_avg": mean_or_none("tempmax_c"),
        "tempmin_avg": mean_or_none("tempmin_c"),
        "temp_avg": mean_or_none("temp_c"),
    }

    if "precip_mm" in df_up.columns:
        rainy_mask = df_up["precip_mm"] > 0
        stats["rainy_days"] = int(rainy_mask.sum())
        stats["dry_days"] = int((~rainy_mask).sum())

    return stats


def _ensure_date_sorted(df: pd.DataFrame) -> pd.DataFrame:
    if "date" not in df.columns:
        raise ValueError("업로드 데이터에 'date' 컬럼이 없습니다.")

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])

    return df.sort_values("date")


def _plot_daily_max_temp(df: pd.DataFrame, out_path: Path) -> None:
    """1. 날짜별 최고기온 선 그래프"""
    df_sorted = _ensure_date_sorted(df)

    if "tempmax_c" not in df_sorted.columns:
        raise ValueError("업로드 데이터에 'tempmax_c' 컬럼이 없습니다.")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    plt.plot(df_sorted["date"], df_sorted["tempmax_c"])
    plt.xlabel("날짜")
    plt.ylabel("최고기온 (℃)")
    plt.title("업로드 데이터: 날짜별 최고기온")
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def _plot_tempmax_hist(df: pd.DataFrame, out_path: Path) -> None:
    """2. 최고기온 분포 히스토그램"""
    if "tempmax_c" not in df.columns:
        raise ValueError("업로드 데이터에 'tempmax_c' 컬럼이 없습니다.")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    plt.hist(df["tempmax_c"].dropna(), bins=20)
    plt.xlabel("최고기온 (℃)")
    plt.ylabel("일수")
    plt.title("업로드 데이터: 최고기온 분포")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def _plot_monthly_mean_temp(df: pd.DataFrame, out_path: Path) -> None:
    """3. 월별 평균 기온 막대그래프 (연-월 기준)"""
    df_sorted = _ensure_date_sorted(df)

    if "temp_c" not in df_sorted.columns:
        raise ValueError("업로드 데이터에 'temp_c' 컬럼이 없습니다.")

    df_local = df_sorted.copy()
    df_local["year_month"] = df_local["date"].dt.to_period("M")
    grouped = df_local.groupby("year_month")["temp_c"].mean()

    if grouped.empty:
        raise ValueError("월별 평균을 계산할 수 있는 데이터가 없습니다.")

    labels = [str(p) for p in grouped.index]
    values = grouped.values

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    x_pos = np.arange(len(labels))
    plt.bar(x_pos, values)
    plt.xticks(x_pos, labels, rotation=45)
    plt.xlabel("연-월")
    plt.ylabel("평균기온 (℃)")
    plt.title("업로드 데이터: 월별 평균기온")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def _plot_rain_vs_no_rain(df: pd.DataFrame, out_path: Path) -> None:
    """4. 비 오는 날 vs 비 안 오는 날 평균 비교 (최고기온, 습도)"""
    if "precip_mm" not in df.columns:
        raise ValueError("업로드 데이터에 'precip_mm' 컬럼이 없습니다.")

    if "tempmax_c" not in df.columns:
        raise ValueError("업로드 데이터에 'tempmax_c' 컬럼이 없습니다.")

    if "humidity" not in df.columns:
        raise ValueError("업로드 데이터에 'humidity' 컬럼이 없습니다.")

    rainy_mask = df["precip_mm"] > 0
    dry_mask = ~rainy_mask

    if not rainy_mask.any() or not dry_mask.any():
        raise ValueError("비 오는 날과 비 안 오는 날이 모두 존재해야 합니다.")

    temp_rain = float(df.loc[rainy_mask, "tempmax_c"].mean())
    hum_rain = float(df.loc[rainy_mask, "humidity"].mean())
    temp_dry = float(df.loc[dry_mask, "tempmax_c"].mean())
    hum_dry = float(df.loc[dry_mask, "humidity"].mean())

    labels = ["최고기온", "습도"]
    values_dry = [temp_dry, hum_dry]
    values_rain = [temp_rain, hum_rain]

    x_pos = np.arange(len(labels))
    width = 0.35

    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    plt.bar(x_pos - width / 2, values_dry, width, label="비 없음")
    plt.bar(x_pos + width / 2, values_rain, width, label="비 있음")
    plt.xticks(x_pos, labels)
    plt.ylabel("값")
    plt.title("업로드 데이터: 비 오는 날 vs 비 안 오는 날 비교")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def _cluster_upload_data(df: pd.DataFrame, k: int = 4):
    """
    업로드 데이터에 대해 k-means를 수행하고
    (1) 각 행의 클러스터 라벨 시리즈
    (2) 클러스터 번호 -> 간단 설명 문자열
    을 함께 반환합니다.
    """
    candidate_features = [
        "tempmax_c",
        "tempmin_c",
        "temp_c",
        "humidity",
        "precip_mm",
        "windspeed_kmh",
        "cloudcover",
    ]

    features = [f for f in candidate_features if f in df.columns]
    if not features:
        raise ValueError("k-means를 수행할 수 있는 기상 관련 수치 컬럼이 없습니다.")

    X = df[features].fillna(0.0).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = max(2, min(k, 8))
    model = KMeans(n_clusters=k, random_state=0, n_init=10)
    labels = model.fit_predict(X_scaled)

    # --- 클러스터 중심(원래 스케일)으로부터 간단 설명 만들기 ---
    centers_scaled = model.cluster_centers_
    centers = scaler.inverse_transform(centers_scaled)  # shape: (k, len(features))

    idx_map = {name: i for i, name in enumerate(features)}

    def _classify_temp(v: float | None) -> str:
        if v is None:
            return ""
        if v >= 27:
            return "매우 더움"
        if v >= 23:
            return "더움"
        if v >= 17:
            return "온화"
        if v >= 10:
            return "서늘"
        return "추움"

    def _classify_humidity(v: float | None) -> str:
        """
        상대습도 구간별 분류
        - 저습: 55% 미만
        - 중간습도: 55% 이상 75% 미만
        - 고습: 75% 이상
        """
        if v is None:
            return ""
        if v >= 75:
            return "고습"
        if v >= 55:
            return "중간습도"
        return "저습"

    def _classify_rain(v: float | None) -> str:
        if v is None:
            return ""
        if v >= 5:
            return "강우형"
        if v >= 1:
            return "약우형"
        return "무강수"

    desc_map: Dict[int, str] = {}

    for c in range(k):
        center = centers[c]

        temp = None
        hum = None
        rain = None

        if "temp_c" in idx_map:
            temp = float(center[idx_map["temp_c"]])
        elif "tempmax_c" in idx_map:
            temp = float(center[idx_map["tempmax_c"]])

        if "humidity" in idx_map:
            hum = float(center[idx_map["humidity"]])
        if "precip_mm" in idx_map:
            rain = float(center[idx_map["precip_mm"]])

        t_word = _classify_temp(temp)
        h_word = _classify_humidity(hum)
        r_word = _classify_rain(rain)

        parts = [w for w in [t_word, h_word] if w]
        base = "·".join(parts) if parts else ""
        if r_word and r_word != "무강수":
            if base:
                base = f"{base}/{r_word}"
            else:
                base = r_word

        if not base:
            base = "일반형"

        desc_map[c] = base

    labels_series = pd.Series(labels, index=df.index)
    return labels_series, desc_map

def _plot_cluster_sizes(df: pd.DataFrame, out_path: Path, k: int = 4) -> None:
    """
    업로드 데이터에 대해 k-means를 수행하고
    클러스터 크기를 막대그래프로 시각화합니다.
    x축 라벨은 클러스터 번호 + 한글 요약(온난·고습형 등)으로 표시합니다.
    """
    # 클러스터 라벨과 자동 생성 요약(desc_map) 계산
    labels, desc_map = _cluster_upload_data(df, k=k)
    counts = labels.value_counts().sort_index()

    clusters = list(counts.index)
    sizes = [int(v) for v in counts.values]

    # 전체 데이터 기준으로 해석한 고정 이름
    CUSTOM_CLUSTER_LABELS = {
        0: "온난·고습형",
        1: "저온·중간습도형",
        2: "온화·중간습도형",
        3: "온난·고습·집중호우형",
    }

    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    x_pos = np.arange(len(clusters))

    # x축 라벨: "0 (온난·고습형)" 이런 식으로 표시
    xticklabels: list[str] = []
    for c in clusters:
        c_int = int(c)

        # 1순위: 전체 데이터 분석에서 확정한 커스텀 이름
        label = CUSTOM_CLUSTER_LABELS.get(c_int)

        # 2순위: 업로드 데이터 기준 자동 생성 요약(desc_map)
        if not label:
            label = desc_map.get(c_int, "")

        if label:
            xticklabels.append(f"{c_int} ({label})")
        else:
            xticklabels.append(str(c_int))

    plt.bar(x_pos, sizes)
    plt.xticks(x_pos, xticklabels, rotation=20, ha="right")
    plt.xlabel("클러스터")
    plt.ylabel("일수")
    plt.title("업로드 데이터: k-means 클러스터 크기")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def _plot_top_hot_days(df: pd.DataFrame, out_path: Path, top_n: int = 5) -> None:
    """6. 가장 더웠던 날 TOP N 가로 막대그래프"""
    df_sorted = _ensure_date_sorted(df)

    if "tempmax_c" not in df_sorted.columns:
        raise ValueError("업로드 데이터에 'tempmax_c' 컬럼이 없습니다.")

    top = df_sorted.nlargest(top_n, "tempmax_c")
    if top.empty:
        raise ValueError("TOP 더운 날을 계산할 수 있는 데이터가 없습니다.")

    dates = [d.strftime("%Y-%m-%d") for d in top["date"]]
    temps = top["tempmax_c"].values

    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    y_pos = np.arange(len(dates))
    plt.barh(y_pos, temps)
    plt.yticks(y_pos, dates)
    plt.xlabel("최고기온 (℃)")
    plt.title(f"업로드 데이터: 가장 더웠던 날 TOP {top_n}")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def build_upload_plots(df_up: pd.DataFrame, out_dir: Path) -> Dict[str, Any]:
    """업로드 데이터(df_up)를 기반으로 6개의 그래프를 생성하고 경로 dict를 반환합니다."""
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Any] = {
        "daily_temp": None,
        "temp_hist": None,
        "monthly_temp": None,
        "rain_compare": None,
        "cluster_sizes": None,
        "top_hot": None,
    }

    daily_temp_path = out_dir / "upload_daily_temp.png"
    temp_hist_path = out_dir / "upload_temp_hist.png"
    monthly_temp_path = out_dir / "upload_monthly_temp.png"
    rain_compare_path = out_dir / "upload_rain_compare.png"
    cluster_sizes_path = out_dir / "upload_cluster_sizes.png"
    top_hot_path = out_dir / "upload_top_hot.png"

    try:
        _plot_daily_max_temp(df_up, daily_temp_path)
        paths["daily_temp"] = f"{out_dir.name}/{daily_temp_path.name}"
    except Exception:
        pass

    try:
        _plot_tempmax_hist(df_up, temp_hist_path)
        paths["temp_hist"] = f"{out_dir.name}/{temp_hist_path.name}"
    except Exception:
        pass

    try:
        _plot_monthly_mean_temp(df_up, monthly_temp_path)
        paths["monthly_temp"] = f"{out_dir.name}/{monthly_temp_path.name}"
    except Exception:
        pass

    try:
        _plot_rain_vs_no_rain(df_up, rain_compare_path)
        paths["rain_compare"] = f"{out_dir.name}/{rain_compare_path.name}"
    except Exception:
        pass

    try:
        _plot_cluster_sizes(df_up, cluster_sizes_path, k=4)
        paths["cluster_sizes"] = f"{out_dir.name}/{cluster_sizes_path.name}"
    except Exception:
        pass

    try:
        _plot_top_hot_days(df_up, top_hot_path, top_n=5)
        paths["top_hot"] = f"{out_dir.name}/{top_hot_path.name}"
    except Exception:
        pass

    return paths
