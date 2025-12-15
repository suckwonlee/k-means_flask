from flask import Flask, render_template, request, redirect, url_for, flash
from pathlib import Path
import io
import ast

import pandas as pd
import numpy as np

from weather.preprocessing import load_and_preprocess, save_processed, preprocess_like_base
from weather.alerts import attach_alerts
from weather.cluster import (
    train_kmeans,
    get_cluster_centers,
    compute_k_diagnostics,
    FEATURES_DEFAULT,
    load_kmeans,
    find_representative_days,
)
from weather.compare import count_alert_days, build_upload_summary, build_upload_plots
from weather.predict import (
    train_tempmax_predictor,
    evaluate_tempmax_predictor,
    predict_weather_for_date,
)


import matplotlib
matplotlib.use("Agg")  # 서버용 백엔드
import matplotlib.pyplot as plt

# 윈도우 기준 한글 폰트
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

PROCESSED_PATH = Path("data/processed/daily_weather.parquet")
PLOTS_DIR = Path("static/plots")


# ===================== 데이터 준비 =====================

def prepare_data() -> pd.DataFrame:
    if PROCESSED_PATH.exists():
        df = pd.read_parquet(PROCESSED_PATH)
    else:
        df = load_and_preprocess()    # data/raw/*.csv 전부 합침
        df = attach_alerts(df)        # 경보 수준 태그
        df = train_kmeans(df, k=4)    # 기본 k=4
        save_processed(df, PROCESSED_PATH)
    return df


df_global: pd.DataFrame = prepare_data()


# ===================== 기본 화면 =====================

@app.route("/")
def dashboard():
    df = df_global.copy()

    # 1) 가장 더운 날, 가장 추운 날
    top_hot = df.sort_values("tempmax_c", ascending=False).head(5)
    top_cold = df.sort_values("tempmin_c").head(5)

    # 2) 호우 특보 TOP5 (완화 기준 + 최소 보장)
    #    - 기본 기준: 일 강수량 60mm 이상
    rain_candidate = df[df["precip_mm"] >= 60.0]
    if rain_candidate.empty:
        heavy_rain_top = df.sort_values("precip_mm", ascending=False).head(5)
    else:
        heavy_rain_top = rain_candidate.sort_values("precip_mm", ascending=False).head(5)

    # 3) 대설 특보 TOP5 (대설주의보 기준 사용, 없으면 상위 5일)
    snow_candidate = df[df["snow_cm"] >= 5.0]
    if snow_candidate.empty:
        heavy_snow_top = df.sort_values("snow_cm", ascending=False).head(5)
    else:
        heavy_snow_top = snow_candidate.sort_values("snow_cm", ascending=False).head(5)

    # 4) 강풍 특보/강풍 상위 TOP5 (기상청 기준 근사)
    #    - 강풍주의보: 육상 풍속 14m/s(≈ 50.4km/h) 이상
    #    - 강풍경보: 육상 풍속 21m/s(≈ 75.6km/h) 이상
    #    - 여기서는 일 평균풍속(windspeed_kmh)만 사용해 근사
    def _has_wind_alert(alerts_value) -> bool:
        if alerts_value is None:
            return False

        # alerts 컬럼이 문자열/리스트/기타 형태인 경우를 모두 처리
        if isinstance(alerts_value, list):
            base_list = alerts_value
        else:
            base_list = [alerts_value]

        for x in base_list:
            s = str(x)
            if "강풍주의보" in s or "강풍경보" in s:
                return True
        return False

    WIND_ADVISORY_KMH = 50.4

    # 1순위: 실제 강풍 특보 수준으로 판정된 날들
    wind_alert_days = df[df["alerts"].apply(_has_wind_alert)]

    if len(wind_alert_days) >= 5:
        strong_wind_top = wind_alert_days.sort_values(
            "windspeed_kmh", ascending=False
        ).head(5)
    else:
        # 우선 알림 있는 날을 모두 포함
        base = wind_alert_days.sort_values("windspeed_kmh", ascending=False)

        # 2순위: 주의보 기준(50.4km/h 이상)에 해당하는 날들로 채우기
        wind_candidate = df[df["windspeed_kmh"] >= WIND_ADVISORY_KMH]
        wind_candidate = wind_candidate.loc[~wind_candidate.index.isin(base.index)]

        strong_wind_top = pd.concat(
            [base, wind_candidate.sort_values("windspeed_kmh", ascending=False)],
            axis=0,
        ).head(5)

        # 그래도 5개가 안 되면, 전체에서 풍속 상위로 추가 채우기
        if len(strong_wind_top) < 5:
            remain = df.loc[~df.index.isin(strong_wind_top.index)]
            extra = remain.sort_values("windspeed_kmh", ascending=False).head(
                5 - len(strong_wind_top)
            )
            strong_wind_top = pd.concat([strong_wind_top, extra], axis=0)

    # 5) 건조 특보 TOP5 (건조주의보 기준 사용, 없으면 상위 5일)
    dry_candidate = df[df["effective_humidity"] <= 35.0]
    if dry_candidate.empty:
        dry_top = df.sort_values("effective_humidity", ascending=True).head(5)
    else:
        dry_top = dry_candidate.sort_values("effective_humidity", ascending=True).head(5)

    # 6) 연도별 요약 표용 데이터
    df["year"] = df["date"].dt.year
    year_stats = []
    for year, g in df.groupby("year"):
        stats = {
            "year": int(year),
            "tempmax_avg": float(round(g["tempmax_c"].mean(), 1)),
            "tempmin_avg": float(round(g["tempmin_c"].mean(), 1)),
            "precip_sum": float(round(g["precip_mm"].sum(), 1)),
        }
        # alerts 컬럼 기준으로 특보 수준 일수 집계
        alert_counts = count_alert_days(g)
        stats.update(alert_counts)
        year_stats.append(stats)

    year_stats = sorted(year_stats, key=lambda x: x["year"])

    return render_template(
        "dashboard.html",
        top_hot=top_hot,
        top_cold=top_cold,
        heavy_rain_top=heavy_rain_top,
        heavy_snow_top=heavy_snow_top,
        strong_wind_top=strong_wind_top,
        dry_top=dry_top,
        year_stats=year_stats,
    )


@app.route("/day/<date_str>")
def day_detail(date_str: str):
    """
    날짜별 상세 화면.
    - 데이터가 있으면 row(Series)와 alerts 리스트를 템플릿에 넘기고
    - 데이터가 없으면 not_found 플래그만 세운 채로 같은 템플릿을 사용한다.
    """
    global df_global
    df = df_global

    # 1) 문자열 → 날짜
    try:
        target_date = pd.to_datetime(date_str).date()
    except Exception:
        # 형식 자체가 잘못된 경우
        return render_template(
            "day_detail.html",
            date=None,
            not_found=True,
            message="잘못된 날짜 형식입니다.",
            row=None,
            alerts=[]
        ), 400

    # 2) date 컬럼 타입 정리
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df_local = df.copy()
        df_local["date"] = pd.to_datetime(df_local["date"])
    else:
        df_local = df

    # 3) 해당 날짜 행 찾기
    day_df = df_local[df_local["date"].dt.date == target_date]

    if day_df.empty:
        # 없는 날짜도 공통 레이아웃 사용
        return render_template(
            "day_detail.html",
            date=target_date,
            not_found=True,
            message="해당 날짜 데이터가 없습니다.",
            row=None,
            alerts=[]
        ), 404

    # 4) 한 줄만 선택
    row = day_df.iloc[0]

    # 5) alerts 정규화
    alerts_value = row.get("alerts")

    if alerts_value is None:
        alerts = []
    else:
        # 1) 먼저 리스트 형태로 통일
        if isinstance(alerts_value, list):
            base_list = alerts_value
        elif isinstance(alerts_value, str):
            text = alerts_value.strip()
            if text.startswith("[") and text.endswith("]"):
                # ["폭염경보 수준"] 같은 문자열일 수 있으니 파싱 시도
                try:
                    parsed = ast.literal_eval(text)
                    if isinstance(parsed, list):
                        base_list = parsed
                    else:
                        base_list = [parsed]
                except Exception:
                    # 파싱 실패하면 그냥 문자열 하나로 취급
                    base_list = [text]
            else:
                base_list = [text]
        else:
            base_list = [alerts_value]

        # 2) 각 원소별로 대괄호/따옴표 정리
        alerts = []
        for x in base_list:
            s = str(x).strip()
            # 양쪽에 붙어 있을 수 있는 [, ], ', " 제거
            s = s.strip("[]'\" ")
            if s:
                alerts.append(s)


    return render_template(
        "day_detail.html",
        date=target_date,
        not_found=False,
        message=None,
        row=row,
        alerts=alerts
    )

# ===================== CSV 비교 =====================

@app.route("/compare", methods=["GET", "POST"])
def compare_view():
    if request.method == "GET":
        return render_template("compare.html")

    file = request.files.get("file")
    if not file or file.filename == "":
        flash("CSV 파일을 선택해 주세요.")
        return redirect(url_for("compare_view"))

    filename = file.filename

    # 1) 확장자 체크
    if not filename.lower().endswith(".csv"):
        flash("CSV 파일만 업로드할 수 있습니다.")
        return redirect(url_for("compare_view"))

    # 2) 파일 내용/크기 체크
    content = file.read()
    if not content:
        flash("빈 파일입니다. 내용이 있는 CSV를 업로드해 주세요.")
        return redirect(url_for("compare_view"))

    max_size = 5 * 1024 * 1024  # 5MB
    if len(content) > max_size:
        flash("파일이 너무 큽니다. 5MB 이하의 CSV만 업로드해 주세요.")
        return redirect(url_for("compare_view"))

    # 3) CSV 읽기
    try:
        df_upload_raw = pd.read_csv(io.BytesIO(content))
    except Exception:
        flash("CSV를 읽는 중 오류가 발생했습니다. 인코딩이나 구분자를 확인해 주세요.")
        return redirect(url_for("compare_view"))

    # 4) 기본 데이터와 같은 전처리 규칙 적용
    try:
        df_up = preprocess_like_base(df_upload_raw)
    except Exception:
        flash("업로드한 CSV를 전처리하는 중 오류가 발생했습니다.")
        return redirect(url_for("compare_view"))

    # 5) 특보 태그 붙이기 (필요 시 사용)
    df_up = attach_alerts(df_up)

    # 6) 업로드 데이터 요약 통계 (전체와 비교 없이 단독 통계만)
    try:
        stats = build_upload_summary(df_up)
    except Exception:
        flash("업로드 데이터 요약 통계를 계산하는 중 오류가 발생했습니다.")
        return redirect(url_for("compare_view"))

    # 7) 업로드 데이터 전용 그래프 6개 생성
    plot_paths = build_upload_plots(df_up, out_dir=PLOTS_DIR)

    return render_template(
        "compare.html",
        upload_filename=filename,
        stats=stats,
        plot_paths=plot_paths,
    )


# ===================== k-means 재학습 =====================

@app.route("/train/cluster", methods=["GET", "POST"])
def train_cluster_view():
    global df_global

    if request.method == "GET":
        years = sorted({d.year for d in df_global["date"]})
        return render_template("train_cluster.html", years=years)

    # ----- k 값 안전 파싱 -----
    raw_k = request.form.get("k", "").strip()
    try:
        k = int(raw_k) if raw_k else 4
    except ValueError:
        k = 4
        flash("k 값이 올바르지 않아 기본값 4로 진행합니다.")

    # k 허용 범위 제한 (2 ~ 12 사이로 고정)
    if k < 2:
        k = 2
        flash("k 최소값은 2입니다. 2로 조정했습니다.")
    elif k > 12:
        k = 12
        flash("k 최대값은 12입니다. 12로 조정했습니다.")

    # ----- 연도 범위 파싱 -----
    start_year_raw = request.form.get("start_year", "").strip()
    end_year_raw = request.form.get("end_year", "").strip()

    df = df_global.copy()

    if start_year_raw:
        try:
            sy = int(start_year_raw)
            df = df[df["date"].dt.year >= sy]
        except ValueError:
            flash("시작 연도 형식이 올바르지 않아 무시했습니다.")

    if end_year_raw:
        try:
            ey = int(end_year_raw)
            df = df[df["date"].dt.year <= ey]
        except ValueError:
            flash("종료 연도 형식이 올바르지 않아 무시했습니다.")

    if df.empty:
        flash("선택한 기간에 데이터가 없습니다.")
        return redirect(url_for("train_cluster_view"))

    df_new = train_kmeans(df, k=k)
    save_processed(df_new, PROCESSED_PATH)
    df_global = df_new

    flash(f"k-means 재학습 완료 (k={k})")
    return redirect(url_for("dashboard"))


# ===================== 클러스터 설명 도우미 =====================

def describe_cluster_row(c: pd.Series) -> str:
    tmax = c["tempmax_c"]
    tmin = c["tempmin_c"]
    hum = c["humidity"]
    pr = c["precip_mm"]
    wind = c["windspeed_kmh"]

    if tmax >= 28 and hum >= 70 and pr >= 3:
        return "무더운 고온다습형 (여름 장마/폭염 계열)"

    if tmax >= 28 and hum < 60 and pr < 1:
        return "덥고 건조한 한여름형"

    if 15 <= tmax < 25 and hum < 60 and pr < 1:
        return "선선하고 건조한 봄/가을형"

    if 15 <= tmax < 25 and hum >= 60 and pr >= 1:
        return "선선하지만 비·구름이 많은 형"

    if tmax < 5 and hum < 60 and pr < 1 and wind >= 10:
        return "춥고 건조한 겨울형 (한파/북서풍 계열)"

    if tmax < 5 and pr >= 1:
        return "추운 강수/눈 형 (겨울 강설/비 계열)"

    return "중간적/전형적인 평상시 날씨"


def classify_scenario_vector(scenario: dict, df: pd.DataFrame):
    """
    사용자가 입력한 시나리오(하루 날씨)를
    - 어느 클러스터에 가장 가까운지
    - 거리 기준으로 이상기후인지
    판정합니다.
    """
    model, scaler, features = load_kmeans()

    # 시나리오에서 k-means에 실제로 사용하는 피처만 뽑기
    vals = []
    for f in features:
        if f in scenario and scenario[f] is not None:
            vals.append(float(scenario[f]))
        else:
            # 안 넣은 값은 전체 데이터의 중앙값으로 채워서 너무 극단적인 값이 되지 않게 함
            vals.append(float(df[f].median()))

    X = np.array(vals, dtype=float).reshape(1, -1)
    X_scaled = scaler.transform(X)

    centers = model.cluster_centers_
    dists = np.linalg.norm(centers - X_scaled, axis=1)
    nearest_idx = int(np.argmin(dists))
    min_dist = float(dists[nearest_idx])

    # 실제 데이터에서 "자기 클러스터 중심까지의 거리" 분포 구해서 95% 기준
    X_all = df[features].fillna(0).values
    X_all_scaled = scaler.transform(X_all)
    labels = model.predict(X_all_scaled)
    d_all = np.linalg.norm(X_all_scaled - centers[labels], axis=1)
    threshold = float(np.quantile(d_all, 0.95))
    is_outlier = min_dist > threshold

    return nearest_idx, min_dist, threshold, is_outlier


# ===================== 클러스터 분석 (그래프) =====================

@app.route("/cluster/analysis")
def cluster_analysis():
    df = df_global.copy()

    # 1) 클러스터 중심 + 설명
    centers_df = get_cluster_centers()
    centers_df["description"] = centers_df.apply(describe_cluster_row, axis=1)
    centers_records = centers_df.to_dict(orient="records")

    # 2) k 진단값 (Elbow / Silhouette)
    k_list, inertias, silhouettes = compute_k_diagnostics(
        df, FEATURES_DEFAULT, k_min=2, k_max=8
    )

    # Silhouette 기준
    # Silhouette 기준으로 가장 점수가 높은 k를 추천값으로 사용
    if k_list and silhouettes:
        sil_arr = np.array(silhouettes, dtype=float)
        best_idx = int(np.argmax(sil_arr))
        recommended_k = int(k_list[best_idx])
    else:
        recommended_k = None

    # 3) 각 클러스터별 대표 날짜 (중심과 가까운 날 상위 n개)
    representative_days = find_representative_days(df, FEATURES_DEFAULT, top_n=3)

    # 4) 그래프 그리기
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Elbow
    plt.figure()
    plt.plot(k_list, inertias, marker="o")
    plt.xlabel("k (클러스터 개수)")
    plt.ylabel("Within-cluster SSE (Inertia)")
    plt.title("Elbow Plot")
    elbow_file = PLOTS_DIR / "elbow.png"
    plt.savefig(elbow_file, bbox_inches="tight")
    plt.close()

    # Silhouette
    plt.figure()
    plt.plot(k_list, silhouettes, marker="o")
    plt.xlabel("k (클러스터 개수)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Scores")
    sil_file = PLOTS_DIR / "silhouette.png"
    plt.savefig(sil_file, bbox_inches="tight")
    plt.close()

    # temp_c vs humidity 군집 산점도 + 경계
    x = df["temp_c"].values
    y = df["humidity"].values
    labels = df["cluster"].values
    cluster_ids = sorted(df["cluster"].unique())

    center_points = centers_df[["temp_c", "humidity"]].values

    x_min, x_max = x.min() - 1, x.max() + 1
    y_min, y_max = y.min() - 5, y.max() + 5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    dists = np.linalg.norm(
        grid[:, None, :] - center_points[None, :, :],
        axis=2
    )
    grid_labels = np.argmin(dists, axis=1)
    Z = grid_labels.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.15, levels=len(cluster_ids))

    for cid in cluster_ids:
        mask = labels == cid
        plt.scatter(
            x[mask],
            y[mask],
            s=8,
            label=f"클러스터 {cid}",
        )

    plt.xlabel("평균기온 (℃)")
    plt.ylabel("습도 (%)")
    plt.title("K-means 클러스터 (평균기온 vs 습도)")
    plt.legend(fontsize=8)
    scatter_file = PLOTS_DIR / "cluster_scatter.png"
    plt.savefig(scatter_file, bbox_inches="tight")
    plt.close()

    return render_template(
        "cluster_analysis.html",
        centers=centers_records,
        elbow_path="plots/elbow.png",
        silhouette_path="plots/silhouette.png",
        scatter_path="plots/cluster_scatter.png",
        k_list=k_list,
        inertias=inertias,
        silhouettes=silhouettes,
        recommended_k=recommended_k,
        representative_days=representative_days,
    )

# ===================== 조건 시나리오 + 군집 판정 =====================

@app.route("/cluster/filter", methods=["GET", "POST"])
def cluster_filter():
    """
    사용자가 '하루 날씨' 조건을 넣으면

    - 그 조건에 가장 가까운 k-means 클러스터 + 설명
    - 95% 거리 기준으로 이상기후 여부
    - 비슷한 날(허용 범위 내)의 군집 분포와 예시 날짜

    를 보여주는 화면입니다.
    """
    df = df_global.copy()

    # 폼 초기값
    form = {
        "temp_c": "",
        "tempmax_c": "",
        "tempmin_c": "",
        "humidity": "",
        "precip_mm": "",
        "windspeed_kmh": "",
        "cloudcover": "",
        "start_date": "",
        "end_date": "",
    }

    scenario = None
    classification = None
    cluster_counts = None
    similar_rows = None
    similar_days_count = None

    if request.method == "POST":
        # 값 읽기
        for key in form.keys():
            form[key] = request.form.get(key, "").strip()

        # 시나리오 숫자값 만들기 (입력 안 한 건 None)
        scenario = {}
        num_fields = [
            "temp_c",
            "tempmax_c",
            "tempmin_c",
            "humidity",
            "precip_mm",
            "windspeed_kmh",
            "cloudcover",
        ]

        parse_error = False
        for f in num_fields:
            raw = form.get(f, "").strip()
            if raw:
                try:
                    scenario[f] = float(raw)
                except ValueError:
                    scenario[f] = None
                    parse_error = True
            else:
                scenario[f] = None

        if parse_error:
            flash("숫자 입력 칸에는 숫자만 입력해 주세요. 잘못된 값은 무시했습니다.")

        # 시나리오에 하나도 안 넣으면 에러
        if all(v is None for v in scenario.values()):
            flash("기온·습도·강수량 등 조건을 최소 한 개 이상 입력해 주세요.")
            return redirect(url_for("cluster_filter"))

        # 날짜 범위 필터 (비슷한 날 찾을 때 사용)
        df_sim = df.copy()
        if form["start_date"]:
            try:
                start = pd.to_datetime(form["start_date"]).date()
                df_sim = df_sim[df_sim["date"] >= start]
            except Exception:
                flash("시작 날짜 형식이 올바르지 않아 무시했습니다.")
        if form["end_date"]:
            try:
                end = pd.to_datetime(form["end_date"]).date()
                df_sim = df_sim[df_sim["date"] <= end]
            except Exception:
                flash("종료 날짜 형식이 올바르지 않아 무시했습니다.")

        # 허용 범위 정의
        tolerances = {
            "temp_c": 2.0,
            "tempmax_c": 2.0,
            "tempmin_c": 2.0,
            "humidity": 5.0,
            "precip_mm": 5.0,
            "windspeed_kmh": 5.0,
            "cloudcover": 10.0,
        }

        # 각 수치마다 허용 범위 안에 드는 날 필터링
        for f in num_fields:
            val = scenario[f]
            if val is not None and f in df_sim.columns:
                tol = tolerances.get(f, 0.0)
                if tol > 0:
                    df_sim = df_sim[
                        (df_sim[f] >= val - tol) &
                        (df_sim[f] <= val + tol)
                    ]

        similar_days_count = int(len(df_sim))

        if similar_days_count > 0:
            # 비슷한 날들의 클러스터 분포
            cluster_counts = (
                df_sim["cluster"]
                .value_counts()
                .sort_index()
                .to_dict()
            )
            similar_rows = (
                df_sim.sort_values("date")
                .head(50)
                .to_dict(orient="records")
            )

        # 시나리오 자체에 대한 군집 판정 + 이상기후 판정
        nearest_idx, min_dist, threshold, is_outlier = classify_scenario_vector(
            scenario, df
        )

        # 해당 클러스터 설명
        centers_df = get_cluster_centers()
        center_row = centers_df[centers_df["cluster"] == nearest_idx].iloc[0]
        desc = describe_cluster_row(center_row)

        classification = {
            "cluster_id": nearest_idx,
            "min_dist": min_dist,
            "threshold95": threshold,
            "is_outlier": is_outlier,
            "description": desc,
        }

    return render_template(
        "cluster_filter.html",
        form=form,
        scenario=scenario,
        classification=classification,
        cluster_counts=cluster_counts,
        similar_rows=similar_rows,
        similar_days_count=similar_days_count,
    )


# ===================== 최고기온 예측 모델 =====================

# ===================== 체감 날씨 예측 모델 =====================


def _compute_simple_feelslike(
    temp_c: float | None,
    wind_kmh: float | None,
    humidity: float | None,
) -> float | None:
    """온도·풍속·습도를 이용한 간단한 체감온도 근사값 계산."""
    if temp_c is None or wind_kmh is None or humidity is None:
        return None

    try:
        t = float(temp_c)
        w_kmh = float(wind_kmh)
        h = float(humidity)
    except (TypeError, ValueError):
        return None

    # 바람이 강할수록, 습도가 높을수록 체감온도 변화가 커지도록 단순 보정
    wind_ms = w_kmh / 3.6
    feels = t + 0.05 * (h - 50.0)
    if wind_ms > 2.0:
        feels -= 0.7 * (wind_ms - 2.0)
    return feels


@app.route("/train/predictor", methods=["GET", "POST"])
def train_predictor_view():
    """랜덤포레스트 기반 체감 날씨 예측 모델 학습 화면."""
    df = df_global.copy()
    if df.empty:
        flash("전역 데이터가 비어 있어 예측 모델을 학습할 수 없습니다.")
        return redirect(url_for("dashboard"))

    metrics = None

    if request.method == "POST":
        try:
            metrics = train_tempmax_predictor(df)
            flash("예측 모델 학습이 완료되었습니다.")
        except Exception as e:
            flash(f"예측 모델 학습 중 오류가 발생했습니다: {e}")
            metrics = None

    if metrics is None:
        metrics = evaluate_tempmax_predictor(df)

    return render_template("train_predictor.html", metrics=metrics)


@app.route("/predict", methods=["GET", "POST"])
def predict_view():
    """
    지정한 날짜의 체감 날씨(온도·바람·하늘상태·강수량)를 예측하는 화면.

    - 기본값은 데이터 마지막 날짜입니다.
    - 선택한 날짜에 관측 데이터가 없어도, 인접한 관측일을 사용해 예측을 시도합니다.
    """
    df = df_global.copy()
    if df.empty:
        flash("데이터가 없어 예측을 수행할 수 없습니다.")
        return render_template("predict.html")

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])

    last_date = df["date"].max()
    target_date_str = str(last_date.date())

    # 선택한 날짜의 "실제 관측값 세트"를 만드는 함수
    def build_obs(ts: pd.Timestamp) -> dict[str, float | None] | None:
        row = df[df["date"] == ts]
        if row.empty:
            return None
        r = row.iloc[0]

        def safe(col: str) -> float | None:
            val = r.get(col)
            if pd.isna(val):
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None

        obs_data: dict[str, float | None] = {
            "tempmax_c": safe("tempmax_c"),
            "tempmin_c": safe("tempmin_c"),
            "temp_c": safe("temp_c"),
            "humidity": safe("humidity"),
            "precip_mm": safe("precip_mm"),
            "windspeed_kmh": safe("windspeed_kmh"),
            "cloudcover": safe("cloudcover"),
        }
        obs_data["feelslike_c"] = _compute_simple_feelslike(
            obs_data["temp_c"],
            obs_data["windspeed_kmh"],
            obs_data["humidity"],
        )
        return obs_data

    obs: dict[str, float | None] | None = build_obs(last_date)
    pred: dict[str, float | None] | None = None
    metrics = evaluate_tempmax_predictor(df)

    if request.method == "POST":
        target_input = request.form.get("target_date", "").strip()
        if not target_input:
            target_input = target_date_str

        try:
            target_ts = pd.to_datetime(target_input)
        except Exception:
            flash("날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식으로 선택해 주세요.")
        else:
            target_date_str = target_input
            obs = build_obs(target_ts)

            try:
                pred_values = predict_weather_for_date(df, target_ts)
            except Exception as e:
                pred_values = None
                flash(f"예측 수행 중 오류가 발생했습니다: {e}")

            if pred_values is None:
                flash(
                    "해당 날짜에 대해 예측을 수행할 수 없습니다. "
                    "모델이 학습되지 않았거나 인접한 관측일 정보가 부족할 수 있습니다."
                )
            else:
                pred = dict(pred_values)
                temp_c = pred.get("temp_c")
                wind_kmh = pred.get("windspeed_kmh")
                humidity = pred.get("humidity")
                pred["feelslike_c"] = _compute_simple_feelslike(
                    temp_c,
                    wind_kmh,
                    humidity,
                )

    return render_template(
        "predict.html",
        target_date=target_date_str,
        obs=obs,
        pred=pred,
        metrics=metrics,
    )
@app.route("/help")
def help_view():
    return render_template("help.html")


if __name__ == "__main__":
    app.run(debug=True)

