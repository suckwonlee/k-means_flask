
# 서울 날씨 K-means Web Service

## 개요

이 프로젝트는 **서울 일별 날씨 데이터**를 이용해

- 기상청 특보/주의보 기준을 단순화한 **경보 수준 태그 자동 부여**
- k-means 클러스터링을 이용한 **날씨 타입 분류**
- 업로드한 CSV와 기본 서울 데이터를 비교하는 **통계/경보 비교**
- (확장용) 일최고기온 예측 모델 학습/예측

을 제공하는 Flask 기반 Web Service입니다.

PyCharm에서 바로 실행할 수 있도록 최소 구조를 포함하고 있으며,
실제 원본 CSV만 `data/raw` 폴더에 위치시키면 동작하도록 설계되어 있습니다.

---

## 디렉터리 구조

```
weather_service/
├─ app.py                  # Flask 진입점
├─ config.py               # CSV 경로/모델 경로 설정
├─ data/
│  ├─ raw/
│  │   └─ seoul_weather_raw.csv        # 사용자가 준비한 원본 CSV (예: Visual Crossing)
│  ├─ processed/
│  │   └─ daily_weather.parquet        # 전처리 + 경보 + 클러스터 결과 캐시
│  └─ models/
│      ├─ kmeans.joblib                # k-means 모델 + 스케일러
│      └─ tempmax_predictor.joblib     # (확장) 일최고기온 예측 모델
├─ weather/
│  ├─ __init__.py
│  ├─ preprocessing.py      # CSV 읽기 + 단위 변환 + 전처리
│  ├─ alerts.py             # 기상청 기준 기반 경보/주의보 조건 처리
│  ├─ cluster.py            # k-means 학습/적용
│  ├─ compare.py            # 기본 데이터 vs 업로드 CSV 비교
│  └─ predict.py            # (확장) 일최고기온 예측 모델 학습/예측
├─ templates/
│  ├─ base.html
│  ├─ dashboard.html
│  ├─ day_detail.html
│  ├─ compare.html
│  ├─ train_cluster.html
│  └─ train_predictor.html
└─ static/
   ├─ css/style.css
   └─ js/main.js (비어있음)
```

---

## 주요 모듈/함수 설명

### 1. `weather.preprocessing`

**역할:** 원본 CSV를 읽어와서 Web Service에서 쓰기 편한 형태로 변환합니다.

- `load_and_preprocess(csv_path: Path | None) -> pd.DataFrame`
  - `config.RAW_CSV_PATH` (기본: `data/raw/seoul_weather_raw.csv`)를 읽어
  - 날짜 컬럼(`date`) 생성
  - 기온(℉ → ℃), 강수량(inch → mm), 적설량(inch → cm), 풍속(mph → km/h) 변환
  - `tempmax_c`, `tempmin_c`, `temp_c`, `feelslikemax_c`,
    `precip_mm`, `snow_cm`, `windspeed_kmh`, `humidity`, `cloudcover` 등을 준비
- `preprocess_like_base(df_raw: pd.DataFrame) -> pd.DataFrame`
  - 업로드된 CSV에 대해서도 동일 방식으로 전처리
  - `/compare` 라우트에서 사용
- `save_processed(df: pd.DataFrame, path: Path)`
  - 전처리 결과를 `parquet` 파일로 저장

### 2. `weather.alerts`

**역할:** 기상청 특보 기준을 단순화하여, 날짜별로 “특보 수준” 태그를 부여합니다.

- `calc_effective_humidity(humidity_series: pd.Series, r: float = 0.7) -> pd.Series`
  - 최근 5일 상대습도를 가중 평균하여 **실효습도**를 근사 계산
  - 건조주의보/경보 조건 판단에 사용
- `attach_alerts(df: pd.DataFrame) -> pd.DataFrame`
  - 입력: 전처리된 일별 날씨 DataFrame
  - 출력: `alerts` 컬럼(list[str])이 추가된 DataFrame
  - 내부 로직:
    - 폭염주의보/경보 수준 (최고 체감온도 33℃/35℃ 이상)
    - 한파주의보/경보 수준 (최저기온 -12℃/-15℃ 이하)
    - 호우주의보/경보 수준 (일강수량 110mm/180mm 이상)
    - 대설주의보/경보 수준 (신적설 5cm/20cm 이상)
    - 강풍주의보/경보 수준 (풍속 50.4/75.6 km/h 이상)
    - 건조주의보/경보 수준 (실효습도 35%/25% 이하)

### 3. `weather.cluster`

**역할:** k-means로 날씨 타입 클러스터를 학습/적용합니다.

- 기본 피처(`FEATURES_DEFAULT`):
  - `tempmax_c`, `tempmin_c`, `temp_c`,
    `humidity`, `precip_mm`, `windspeed_kmh`, `cloudcover`
- `train_kmeans(df: pd.DataFrame, features: list[str] | None, k: int) -> pd.DataFrame`
  - StandardScaler로 정규화 후 k-means 학습
  - `data/models/kmeans.joblib`에 모델/스케일러 저장
  - 각 행에 `cluster` 컬럼을 붙인 DataFrame 반환
  - `/train/cluster` 라우트에서 사용
- `apply_kmeans(df: pd.DataFrame) -> pd.DataFrame`
  - 저장된 모델을 불러와 새 데이터에 클러스터 ID를 부여

### 4. `weather.compare`

**역할:** 기본 데이터 vs 업로드 CSV의 통계/경보 일수를 비교합니다.

- `count_alert_days(df: pd.DataFrame) -> dict`
  - 총 일수
  - “폭염”, “한파”, “호우”, “건조” 태그가 붙은 일수 카운트
- `compare_summary(df_base: pd.DataFrame, df_up: pd.DataFrame)`
  - 각 데이터셋에 대해
    - 평균 최고/최저기온
    - 총 강수량
    - 경보 수준 태그 일수
  - 를 계산하여 `/compare` 템플릿에 전달할 수 있는 dict 쌍을 반환

### 5. `weather.predict` (확장용)

**역할:** 일최고기온 예측 모델의 골격을 제공합니다.

- `train_tempmax_predictor(df: pd.DataFrame) -> None`
  - 전일의 최고/최저기온, 습도, 강수량을 피처로 사용하는 RandomForest 모델 학습
  - `data/models/tempmax_predictor.joblib`에 저장
- `predict_tempmax_next_day(df: pd.DataFrame, target_date) -> float | None`
  - 특정 날짜 기준 전일 데이터를 이용해 다음 날 최고기온 예측

실제 과제에서 예측 기능까지 포함하고 싶다면,
Flask에 `/train/predictor`, `/predict` 라우트를 추가해 이 모듈을 사용하면 됩니다.

---

## Flask 라우트 개요

### `/` (대시보드)

- 기능:
  - 전체 데이터 중
    - **가장 더운 날 TOP 5**
    - **가장 추운 날 TOP 5**
  - 를 표로 보여주고, 각 날짜에 연결되는 링크 제공
- 사용 템플릿: `templates/dashboard.html`
- 사용 데이터:
  - `df_global` (전역 캐시 DataFrame)
  - 각 행의 `alerts`, `tempmax_c`, `tempmin_c`, `date`

### `/day/<date_str>` (날짜별 상세)

- 기능:
  - 특정 날짜의
    - 기본 값(최고/최저/평균 기온, 강수량, 습도, 풍속)
    - **경보 수준 태그 목록**
    - **k-means 클러스터 ID**
  - 를 상세 페이지로 표시
- 사용 템플릿: `templates/day_detail.html`

### `/compare` (CSV 업로드 & 비교)

- GET:
  - CSV 업로드 폼 표시
- POST:
  - 업로드된 CSV를 `preprocess_like_base` + `attach_alerts`로 처리
  - `compare_summary(df_global, df_upload)`로
    - 평균 최고/최저 기온
    - 총 강수량
    - 폭염/한파/호우/건조 일수
  - 를 계산하여 양쪽을 표로 비교
- 사용 템플릿: `templates/compare.html`

### `/train/cluster` (k-means 재학습)

- GET:
  - 사용 가능한 연도 목록(`df_global["date"].dt.year`)을 받아
    - k 값
    - 시작/종료 연도
  - 를 선택하는 폼 표시
- POST:
  - 선택된 기간으로 `df_global` 슬라이스
  - `train_kmeans(df_slice, k)` 호출
  - 새 `daily_weather.parquet` 저장, `df_global` 갱신
  - 플래시 메시지로 “k-means 재학습 완료” 표시

### (확장) `/train/predictor`, `/predict`

- `weather.predict` 모듈의 함수를 연결해
  - 예측 모델 학습
  - 특정 날짜 기준 다음 날 최고기온 예측 + 폭염/한파 수준 설명
  - 기능을 추가할 수 있습니다.

---

## 실행 방법

1. Python 가상환경 생성 후 진입
2. `requirements.txt` 설치
3. `data/raw` 폴더에 Visual Crossing 등에서 받은
   서울 일별 날씨 CSV를 `seoul_weather_raw.csv` 이름으로 저장
4. 프로젝트 루트에서:

```bash
python app.py
```

5. 브라우저에서 `http://127.0.0.1:5000/` 접속

---

## PDF 보고서에 활용 가능한 포인트

- 기상청 특보 기준(폭염/한파/호우/대설/강풍/건조)을
  실제 수식/조건으로 구현한 부분
- k-means를 통한 **날씨 타입 클러스터링** 과정
  - 사용한 피처 목록
  - k 값 선택 이유 (Elbow / Silhouette 그래프 등 추가 가능)
- CSV 업로드 비교 기능:
  - 서울 vs 다른 도시/기간의
    - 평균 기온/강수량/경보 일수 비교
- (확장 시) 예측 모델 학습/평가:
  - MAE/RMSE, 폭염/한파 예측 성공 사례 등

이 설계를 기반으로 기능을 점진적으로 채워 넣으면,
“K-means 학습 및 결과 확인 Web Service” 과제를
코드 + 웹 데모 + PDF 보고서까지 한 번에 연결할 수 있습니다.
