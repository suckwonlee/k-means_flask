
from pathlib import Path

# 기본 CSV 경로 (사용자가 내려받은 원본 CSV 이름에 맞춰 수정)
RAW_CSV_PATH = Path("data/raw/seoul_weather_raw.csv")

# 전처리 후 저장 위치
PROCESSED_PATH = Path("data/processed/daily_weather.parquet")

# 모델 저장 폴더
MODELS_DIR = Path("data/models")
