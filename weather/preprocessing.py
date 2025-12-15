from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")


# ---------------- 공통 유틸 ----------------

def f_to_c(v):
    """화씨(F) → 섭씨(℃)"""
    return (v - 32.0) * 5.0 / 9.0


def _read_all_raw(csv_path: Path | None = None) -> pd.DataFrame:
    """
    - csv_path가 주어지면 그 파일만 읽고,
    - 없으면 data/raw 안의 모든 .csv 파일을 읽어서 concat 합니다.
    """
    if csv_path is not None:
        files = [csv_path]
    else:
        files = sorted(RAW_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError("data/raw 폴더에 CSV 파일이 없습니다.")

    frames: list[pd.DataFrame] = []
    for f in files:
        df_part = pd.read_csv(f)
        frames.append(df_part)

    df = pd.concat(frames, ignore_index=True)
    return df


def _convert_temp_by_date(temp_series: pd.Series,
                          date_series: pd.Series) -> pd.Series:
    """
    2022-01-01 이전은 화씨(F)로 보고 섭씨(℃)로 변환,
    그 이후는 이미 섭씨라고 가정하고 그대로 사용합니다.
    """
    s = pd.to_numeric(temp_series, errors="coerce")
    out = s.copy()

    mask_f = pd.to_datetime(date_series) < pd.Timestamp("2022-01-01")
    out[mask_f] = f_to_c(s[mask_f])

    return out


# ---------------- 메인 전처리 ----------------

def load_and_preprocess(csv_path: Path | None = None) -> pd.DataFrame:
    """
    원본 CSV들을 읽어서 날짜/단위 변환을 적용한 DataFrame을 반환합니다.

    - 1994-01-01 ~ 2021-12-31 : temp 계열은 화씨(F) → 섭씨(℃) 변환
    - 2022-01-01 ~ 2023-12-31 : temp 계열은 이미 섭씨(℃)라고 가정하고 그대로 사용
    """
    df = _read_all_raw(csv_path)

    # ----- 날짜 처리 -----
    if "datetime" in df.columns:
        df["date"] = pd.to_datetime(df["datetime"]).dt.date
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    else:
        raise ValueError("datetime 또는 date 컬럼이 필요합니다.")

    df["date"] = pd.to_datetime(df["date"])

    # ----- 온도: 날짜 기준으로 F→C 변환 -----
    # tempmax, tempmin, temp, feelslikemax, feelslikemin 모두 동일 규칙 적용
    if "tempmax" in df.columns:
        df["tempmax_c"] = _convert_temp_by_date(df["tempmax"], df["date"])
    if "tempmin" in df.columns:
        df["tempmin_c"] = _convert_temp_by_date(df["tempmin"], df["date"])
    if "temp" in df.columns:
        df["temp_c"] = _convert_temp_by_date(df["temp"], df["date"])
    if "feelslikemax" in df.columns:
        df["feelslikemax_c"] = _convert_temp_by_date(df["feelslikemax"], df["date"])
    if "feelslikemin" in df.columns:
        df["feelslikemin_c"] = _convert_temp_by_date(df["feelslikemin"], df["date"])

    # ----- 강수/적설/풍속 -----
    # 이 데이터셋은 metric 기준(mm, cm, km/h)이라고 보고 값만 정리합니다.
    if "precip" in df.columns:
        df["precip_mm"] = pd.to_numeric(df["precip"], errors="coerce").fillna(0.0)
    else:
        df["precip_mm"] = 0.0

    if "snow" in df.columns:
        df["snow_cm"] = pd.to_numeric(df["snow"], errors="coerce").fillna(0.0)
    else:
        df["snow_cm"] = 0.0

    if "windspeed" in df.columns:
        df["windspeed_kmh"] = pd.to_numeric(
            df["windspeed"], errors="coerce"
        ).fillna(0.0)
    else:
        df["windspeed_kmh"] = 0.0

    # ----- 기타 보정 -----
    if "humidity" in df.columns:
        df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce").fillna(0.0)
    else:
        df["humidity"] = 0.0

    if "cloudcover" in df.columns:
        df["cloudcover"] = pd.to_numeric(df["cloudcover"], errors="coerce").fillna(0.0)
    else:
        df["cloudcover"] = 0.0

    # 모델/화면에서 안 쓰는 컬럼은 있으면 삭제
    drop_cols = [
        "name",
        "resolvedAddress",
        "address",
        "timezone",
        "stations",
        "description",
        "icon",
        "conditions",
    ]
    existing_drop = [c for c in drop_cols if c in df.columns]
    if existing_drop:
        df = df.drop(columns=existing_drop)

    return df


def preprocess_like_base(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    업로드 CSV에도 기본 CSV와 같은 규칙을 적용합니다.
    (마찬가지로 2022-01-01 이전은 F, 이후는 C라고 본다.)
    """
    df = df_raw.copy()

    if "datetime" in df.columns and "date" not in df.columns:
        df["date"] = pd.to_datetime(df["datetime"]).dt.date
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    else:
        raise ValueError("업로드 CSV에는 datetime 또는 date 컬럼이 필요합니다.")

    df["date"] = pd.to_datetime(df["date"])

    if "tempmax" in df.columns:
        df["tempmax_c"] = _convert_temp_by_date(df["tempmax"], df["date"])
    if "tempmin" in df.columns:
        df["tempmin_c"] = _convert_temp_by_date(df["tempmin"], df["date"])
    if "temp" in df.columns:
        df["temp_c"] = _convert_temp_by_date(df["temp"], df["date"])
    if "feelslikemax" in df.columns:
        df["feelslikemax_c"] = _convert_temp_by_date(df["feelslikemax"], df["date"])
    if "feelslikemin" in df.columns:
        df["feelslikemin_c"] = _convert_temp_by_date(df["feelslikemin"], df["date"])

    if "precip" in df.columns:
        df["precip_mm"] = pd.to_numeric(df["precip"], errors="coerce").fillna(0.0)
    else:
        df["precip_mm"] = 0.0

    if "snow" in df.columns:
        df["snow_cm"] = pd.to_numeric(df["snow"], errors="coerce").fillna(0.0)
    else:
        df["snow_cm"] = 0.0

    if "windspeed" in df.columns:
        df["windspeed_kmh"] = pd.to_numeric(
            df["windspeed"], errors="coerce"
        ).fillna(0.0)
    else:
        df["windspeed_kmh"] = 0.0

    if "humidity" in df.columns:
        df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce").fillna(0.0)
    else:
        df["humidity"] = 0.0

    if "cloudcover" in df.columns:
        df["cloudcover"] = pd.to_numeric(df["cloudcover"], errors="coerce").fillna(0.0)
    else:
        df["cloudcover"] = 0.0

    drop_cols = [
        "name",
        "resolvedAddress",
        "address",
        "timezone",
        "stations",
        "description",
        "icon",
        "conditions",
    ]
    existing_drop = [c for c in drop_cols if c in df.columns]
    if existing_drop:
        df = df.drop(columns=existing_drop)

    return df


def save_processed(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
