"""
k-means 클러스터 0,1,2,3이 어떤 날씨 조건으로 묶였는지 확인하는 도구 스크립트.

- weather.preprocessing.load_and_preprocess()로 기본 데이터를 불러오고
- weather.cluster.FEATURES_DEFAULT 기준으로 k-means를 다시 학습한 뒤
- 각 클러스터의 중심값과 간단 요약 라벨을 콘솔에 출력합니다.

※ 주의
- 프로젝트 루트(Flask 앱 실행하던 위치)에서 실행해야 합니다.
- data/raw 아래에 원본 CSV가 있는 상태여야 합니다.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from weather.preprocessing import load_and_preprocess
from weather.cluster import FEATURES_DEFAULT


def classify_temp(v: float | None) -> str:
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


def classify_humidity(v: float | None) -> str:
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


def classify_rain(v: float | None) -> str:
    if v is None:
        return ""
    if v >= 5:
        return "강우형"
    if v >= 1:
        return "약우형"
    return "무강수"


def analyze_clusters(k: int = 4) -> None:
    print("=== 원본 데이터 로딩 및 전처리 ===")
    df = load_and_preprocess()
    print(f"- 전체 행 개수: {len(df)}")

    missing_features = [f for f in FEATURES_DEFAULT if f not in df.columns]
    if missing_features:
        print(f"[경고] 데이터에 없는 컬럼: {missing_features}")
        print("      이 컬럼들은 클러스터 중심 출력에서 제외됩니다.")

    df_feat = df.dropna(subset=[f for f in FEATURES_DEFAULT if f in df.columns]).copy()
    print(f"- 결측 제거 후 학습용 행 개수: {len(df_feat)}")

    X = df_feat[[f for f in FEATURES_DEFAULT if f in df_feat.columns]].values

    print("=== k-means 학습 ===")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = max(2, min(k, 8))
    model = KMeans(n_clusters=k, random_state=0, n_init=10)
    labels = model.fit_predict(X_scaled)

    centers_scaled = model.cluster_centers_
    centers = scaler.inverse_transform(centers_scaled)

    idx_map = {name: i for i, name in enumerate([f for f in FEATURES_DEFAULT if f in df_feat.columns])}

    print(f"- 사용 특징: {[f for f in FEATURES_DEFAULT if f in df_feat.columns]}")
    print(f"- 클러스터 개수: {k}")
    print()

    print("=== 클러스터별 중심값 및 요약 ===")
    for c in range(k):
        mask = labels == c
        size = int(mask.sum())
        center = centers[c]

        temp = None
        tempmax = None
        tempmin = None
        hum = None
        rain = None
        wind = None
        cloud = None

        if "temp_c" in idx_map:
            temp = float(center[idx_map["temp_c"]])
        if "tempmax_c" in idx_map:
            tempmax = float(center[idx_map["tempmax_c"]])
        if "tempmin_c" in idx_map:
            tempmin = float(center[idx_map["tempmin_c"]])
        if "humidity" in idx_map:
            hum = float(center[idx_map["humidity"]])
        if "precip_mm" in idx_map:
            rain = float(center[idx_map["precip_mm"]])
        if "windspeed_kmh" in idx_map:
            wind = float(center[idx_map["windspeed_kmh"]])
        if "cloudcover" in idx_map:
            cloud = float(center[idx_map["cloudcover"]])

        t_word = classify_temp(temp if temp is not None else tempmax)
        h_word = classify_humidity(hum)
        r_word = classify_rain(rain)

        parts = [w for w in [t_word, h_word] if w]
        base = "·".join(parts) if parts else ""
        if r_word and r_word != "무강수":
            if base:
                base = f"{base}/{r_word}"
            else:
                base = r_word
        if not base:
            base = "일반형"

        print(f"[클러스터 {c}]")
        print(f"- 데이터 개수: {size}일")
        print(f"- 요약 라벨: {base}")

        if temp is not None:
            print(f"- temp_c(평균기온): {temp:.1f} ℃")
        if tempmax is not None:
            print(f"- tempmax_c(최고기온): {tempmax:.1f} ℃")
        if tempmin is not None:
            print(f"- tempmin_c(최저기온): {tempmin:.1f} ℃")
        if hum is not None:
            print(f"- humidity(습도): {hum:.1f} %")
        if rain is not None:
            print(f"- precip_mm(강수량): {rain:.2f} mm")
        if wind is not None:
            print(f"- windspeed_kmh(풍속): {wind:.1f} km/h")
        if cloud is not None:
            print(f"- cloudcover(운량): {cloud:.1f} %")

        print()

    print("=== 분석 완료 ===")
    print("이 출력값을 기준으로 클러스터 0,1,2,3에 붙일 한글 설명을 조정하면 됩니다.")


if __name__ == "__main__":
    analyze_clusters(k=4)
