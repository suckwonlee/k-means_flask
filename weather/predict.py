from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

MODELS_DIR = Path("data/models")
PRED_MODEL_PATH = MODELS_DIR / "tempmax_predictor.joblib"

# 모델이 한 번에 예측할 대상 컬럼들
TARGET_COLS = [
    "tempmax_c",      # 최고기온(℃)
    "tempmin_c",      # 최저기온(℃)
    "temp_c",         # 평균기온(℃)
    "humidity",       # 상대습도(%)
    "precip_mm",      # 강수량(mm)
    "windspeed_kmh",  # 풍속(km/h)
    "cloudcover",     # 하늘상태(운량, %)
]

# 입력 피처로 사용할 "전날 값" 컬럼들
FEATURE_COLS = [
    "tempmax_prev",
    "tempmin_prev",
    "humidity_prev",
    "precip_prev",
    "windspeed_prev",
    "cloudcover_prev",
]


def _build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """전일 정보 기반 피처/타깃용 DataFrame 생성."""
    required = {"date"} | set(TARGET_COLS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"예측 모델 학습에 필요한 컬럼이 없습니다: {sorted(missing)}")

    df_local = df.sort_values("date").reset_index(drop=True).copy()

    if not pd.api.types.is_datetime64_any_dtype(df_local["date"]):
        df_local["date"] = pd.to_datetime(df_local["date"])

    # 전날 값 피처 생성
    df_local["tempmax_prev"] = df_local["tempmax_c"].shift(1)
    df_local["tempmin_prev"] = df_local["tempmin_c"].shift(1)
    df_local["humidity_prev"] = df_local["humidity"].shift(1)
    df_local["precip_prev"] = df_local["precip_mm"].shift(1)
    df_local["windspeed_prev"] = df_local["windspeed_kmh"].shift(1)
    df_local["cloudcover_prev"] = df_local["cloudcover"].shift(1)

    feat_df = df_local.dropna(subset=FEATURE_COLS + TARGET_COLS).copy()

    # 평가용으로 쓸 최고기온 타깃도 별도로 남겨둔다.
    feat_df["target_tempmax"] = feat_df["tempmax_c"]
    return feat_df


def train_tempmax_predictor(df: pd.DataFrame) -> Dict[str, Any]:
    """
    여러 날씨 요소(온도/습도/강수량/바람/하늘상태)를 동시에 예측하는
    RandomForest 회귀 모델을 학습하고 저장한다.

    반환값: 최고기온(target_tempmax)에 대한 평가 지표 딕셔너리
      - n_samples: 사용된 전체 샘플 수
      - n_train / n_test
      - mae: 평균 절대 오차
      - rmse: 제곱근 평균 제곱 오차
      - within_1: |오차| ≤ 1℃ 비율
      - within_2: |오차| ≤ 2℃ 비율
    """
    feat_df = _build_feature_frame(df)

    if len(feat_df) < 50:
        raise ValueError("학습에 사용할 데이터가 너무 적습니다 (50일 이상 필요).")

    X = feat_df[FEATURE_COLS].values
    Y = feat_df[TARGET_COLS].values
    y_temp = feat_df["target_tempmax"].values

    n_total = len(feat_df)
    test_size = min(365, max(int(n_total * 0.2), 1))
    split_idx = n_total - test_size

    X_train, X_test = X[:split_idx], X[split_idx:]
    Y_train, Y_test = Y[:split_idx], Y[split_idx:]
    y_train_temp, y_test_temp = y_temp[:split_idx], y_temp[split_idx:]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=10,
        n_jobs=-1,
    )
    model.fit(X_train, Y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, PRED_MODEL_PATH)

    # 최고기온에 대해서만 평가 지표 계산
    Y_pred_test = model.predict(X_test)
    y_pred_temp = Y_pred_test[:, 0]

    errors = y_pred_temp - y_test_temp
    abs_err = np.abs(errors)

    mae = float(abs_err.mean())
    rmse = float(np.sqrt((errors ** 2).mean()))
    within_1 = float((abs_err <= 1.0).mean())
    within_2 = float((abs_err <= 2.0).mean())

    metrics: Dict[str, Any] = {
        "n_samples": int(n_total),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "mae": mae,
        "rmse": rmse,
        "within_1": within_1,
        "within_2": within_2,
    }
    return metrics


def load_tempmax_predictor() -> Optional[RandomForestRegressor]:
    """저장된 RandomForest 모델 로드. 없으면 None 반환."""
    if not PRED_MODEL_PATH.exists():
        return None
    model: RandomForestRegressor = joblib.load(PRED_MODEL_PATH)
    return model


def evaluate_tempmax_predictor(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    현재 저장된 모델을 전체 데이터에 대해 다시 평가.

    여러 타깃 중 '최고기온'에 대해서만
    train_tempmax_predictor와 동일한 방식으로 오차 분포를 계산한다.

    단, 이전 버전(4개 피처)으로 학습된 모델을 그대로 로드한 경우
    FEATURE_COLS(6개)와 피처 수가 맞지 않으므로
    이때는 평가를 수행하지 않고 None을 반환한다.
    """
    model = load_tempmax_predictor()
    if model is None:
        return None

    feat_df = _build_feature_frame(df)
    if len(feat_df) == 0:
        return None

    X = feat_df[FEATURE_COLS].values
    Y = feat_df[TARGET_COLS].values
    y_true_temp = Y[:, 0]

    # 예전 모델(4피처)과 새로운 코드(6피처)가 섞여 있을 때 안전장치
    n_features = getattr(model, "n_features_in_", None)
    if n_features is not None and X.shape[1] != n_features:
        # 모델이 옛날 버전이거나, 코드와 맞지 않는 경우 → 평가 스킵
        return None

    try:
        Y_pred = model.predict(X)
    except ValueError:
        # 혹시라도 다른 이유로 피처 수가 맞지 않으면 평가 스킵
        return None

    y_pred_temp = Y_pred[:, 0]

    errors = y_pred_temp - y_true_temp
    abs_err = np.abs(errors)

    mae = float(abs_err.mean())
    rmse = float(np.sqrt((errors ** 2).mean()))
    within_1 = float((abs_err <= 1.0).mean())
    within_2 = float((abs_err <= 2.0).mean())

    metrics: Dict[str, Any] = {
        "n_samples": int(len(feat_df)),
        "mae": mae,
        "rmse": rmse,
        "within_1": within_1,
        "within_2": within_2,
    }
    return metrics


def predict_tempmax_next_day(df: pd.DataFrame, base_date) -> Optional[float]:
    """
    (이전 버전 호환용) base_date 기준 다음 날 최고기온 예측.

    현재 모델은 여러 타깃을 동시에 예측하지만,
    이 함수는 최고기온 하나만 필요로 하는 기존 코드와의 호환을 위해 남겨 둔다.
    """
    model = load_tempmax_predictor()
    if model is None:
        return None

    df_local = df.sort_values("date").reset_index(drop=True).copy()

    try:
        base_ts = pd.to_datetime(base_date)
    except Exception:
        return None

    row = df_local[df_local["date"] == base_ts]
    if row.empty:
        return None

    r = row.iloc[0]

    def safe_float(val) -> Optional[float]:
        if pd.isna(val):
            return None
        return float(val)

    feats_row = [
        safe_float(r.get("tempmax_c")),
        safe_float(r.get("tempmin_c")),
        safe_float(r.get("humidity")),
        safe_float(r.get("precip_mm")),
        safe_float(r.get("windspeed_kmh")),
        safe_float(r.get("cloudcover")),
    ]

    if any(v is None for v in feats_row):
        return None

    feats = np.array(feats_row, dtype=float).reshape(1, -1)
    y_pred = model.predict(feats)[0]
    return float(y_pred[0])


def predict_weather_for_date(
    df: pd.DataFrame,
    target_date,
) -> Optional[Dict[str, float]]:
    """
    지정한 날짜의 '체감 날씨'를 구성하는 여러 요소를 한 번에 예측한다.

    - tempmax_c, tempmin_c, temp_c
    - humidity
    - precip_mm
    - windspeed_kmh
    - cloudcover

    target_date에 관측 데이터가 없어도,
    feature frame에서 날짜가 가장 가까운 행을 골라 예측을 시도한다.
    """
    model = load_tempmax_predictor()
    if model is None:
        return None

    feat_df = _build_feature_frame(df)
    if feat_df.empty:
        return None

    if not pd.api.types.is_datetime64_any_dtype(feat_df["date"]):
        feat_df["date"] = pd.to_datetime(feat_df["date"])

    try:
        target_ts = pd.to_datetime(target_date)
    except Exception:
        return None

    # 1) 같은 날짜가 있는 경우 우선 사용
    row_df = feat_df[feat_df["date"] == target_ts]
    if row_df.empty:
        # 2) target_date 이전/이후 중 가장 가까운 날짜 찾기
        before = feat_df[feat_df["date"] < target_ts]
        after = feat_df[feat_df["date"] > target_ts]

        candidates = []
        if not before.empty:
            candidates.append(before.iloc[-1])
        if not after.empty:
            candidates.append(after.iloc[0])

        if not candidates:
            return None

        if len(candidates) == 2:
            b_row, a_row = candidates
            b_diff = abs((target_ts - b_row["date"]).days)
            a_diff = abs((a_row["date"] - target_ts).days)
            chosen = b_row if b_diff <= a_diff else a_row
        else:
            chosen = candidates[0]

        row_df = pd.DataFrame([chosen])

    X = row_df[FEATURE_COLS].values
    if X.size == 0:
        return None
    if np.isnan(X).any():
        return None

    Y_pred = model.predict(X)[0]

    result: Dict[str, float] = {}
    for idx, col in enumerate(TARGET_COLS):
        result[col] = float(Y_pred[idx])

    return result


# 옛 이름과의 호환을 위해 alias 유지
def predict_tempmax_for_date(df: pd.DataFrame, target_date) -> Optional[float]:
    pred = predict_weather_for_date(df, target_date)
    if pred is None:
        return None
    return float(pred["tempmax_c"])
