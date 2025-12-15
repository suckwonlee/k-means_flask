from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

MODELS_DIR = Path("data/models")
MODEL_PATH = MODELS_DIR / "kmeans.joblib"

# k-means에 사용할 기본 피처 목록
FEATURES_DEFAULT = [
    "tempmax_c",
    "tempmin_c",
    "temp_c",
    "humidity",
    "precip_mm",
    "windspeed_kmh",
    "cloudcover",
]


def train_kmeans(df: pd.DataFrame,
                 features: list[str] | None = None,
                 k: int = 4) -> pd.DataFrame:
    """
    k-means를 학습하고 각 일자에 클러스터 ID를 붙입니다.
    """
    if features is None:
        features = FEATURES_DEFAULT

    X = df[features].fillna(0).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=k, random_state=42, n_init="auto")
    model.fit(X_scaled)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "scaler": scaler, "features": features},
        MODEL_PATH
    )

    labels = model.predict(X_scaled)
    df_out = df.copy()
    df_out["cluster"] = labels
    return df_out


def load_kmeans():
    """
    저장된 k-means 모델, 스케일러, 피처 목록을 불러옵니다.
    """
    data = joblib.load(MODEL_PATH)
    return data["model"], data["scaler"], data["features"]


def apply_kmeans(df: pd.DataFrame) -> pd.DataFrame:
    """
    저장된 모델을 사용해 새 데이터에 클러스터 ID를 부여합니다.
    """
    model, scaler, features = load_kmeans()
    X = df[features].fillna(0).values
    X_scaled = scaler.transform(X)
    labels = model.predict(X_scaled)

    df_out = df.copy()
    df_out["cluster"] = labels
    return df_out


def get_cluster_centers() -> pd.DataFrame:
    """
    현재 저장된 k-means 모델의 클러스터 중심을
    원래 단위(℃, %, mm, km/h) 기준으로 DataFrame으로 반환합니다.
    """
    model, scaler, features = load_kmeans()
    centers_scaled = model.cluster_centers_
    centers = scaler.inverse_transform(centers_scaled)
    df_centers = pd.DataFrame(centers, columns=features)
    df_centers["cluster"] = range(len(df_centers))
    cols = ["cluster"] + features
    return df_centers[cols]


def compute_k_diagnostics(df: pd.DataFrame,
                          features: list[str] | None = None,
                          k_min: int = 2,
                          k_max: int = 8):
    """
    Elbow / Silhouette 분석용 진단값을 계산합니다.
    """
    if features is None:
        features = FEATURES_DEFAULT

    X = df[features].fillna(0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_list = []
    inertias = []
    silhouettes = []

    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = km.fit_predict(X_scaled)
        k_list.append(k)
        inertias.append(float(km.inertia_))

        sil = silhouette_score(X_scaled, labels)
        silhouettes.append(float(sil))

    return k_list, inertias, silhouettes

def find_representative_days(df: pd.DataFrame,
                             features: list[str] | None = None,
                             top_n: int = 3) -> dict[int, list[dict]]:
    """
    각 클러스터별로 '중심과 가장 가까운 날짜'를 top_n개씩 찾아서 반환합니다.

    반환 형식:
        {
            0: [ { "date": 날짜, "distance": 거리, "temp_c": 값, "humidity": 값 }, ... ],
            1: [ ... ],
            ...
        }
    """
    if "cluster" not in df.columns:
        raise ValueError("DataFrame에 'cluster' 컬럼이 필요합니다.")

    model, scaler, model_features = load_kmeans()

    # 기본값: 모델이 학습에 사용한 피처 목록
    if features is None:
        features = model_features

    # 혹시라도 df에 없는 컬럼이 있다면 에러를 내는 대신 조용히 건너뛰는 것보다
    # 바로 알려주는 편이 디버깅에 낫다고 판단했습니다.
    for f in features:
        if f not in df.columns:
            raise ValueError(f"대표 날짜 계산에 필요한 컬럼이 없습니다: {f}")

    result: dict[int, list[dict]] = {}

    for cid in sorted(df["cluster"].unique()):
        df_c = df[df["cluster"] == cid]
        if df_c.empty:
            continue

        X = df_c[features].fillna(0).values
        X_scaled = scaler.transform(X)

        center_scaled = model.cluster_centers_[cid]
        dists = np.linalg.norm(X_scaled - center_scaled, axis=1)

        order = np.argsort(dists)[:top_n]

        reps: list[dict] = []
        for idx in order:
            row = df_c.iloc[idx]
            reps.append(
                {
                    "date": row["date"],
                    "distance": float(dists[idx]),
                    "temp_c": float(row.get("temp_c", 0.0)),
                    "humidity": float(row.get("humidity", 0.0)),
                    "precip_mm": float(row.get("precip_mm", 0.0)),
                }
            )

        result[int(cid)] = reps

    return result
