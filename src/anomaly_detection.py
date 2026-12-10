"""
Módulo 3: Ingeniería de características sobre ventanas móviles, reducción de dimensionalidad
con PCA y detección de anomalías espectrales (Isolation Forest, LOF y pares de Lehmer).
Cubre OP3 y responde a PI3.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def extract_sliding_window_features(zeros_df: pd.DataFrame, window_size: int = 20, step: int = 5) -> pd.DataFrame:
    """
    Transforma la secuencia unidimensional de espaciamientos normalizados en una
    matriz multivariante de 7 características estadísticas sobre ventanas móviles.
    """
    spacings = zeros_df["unfolded_spacing"].to_numpy()
    gammas = zeros_df["gamma"].to_numpy()
    records = []

    for start in range(0, len(spacings) - window_size + 1, step):
        w = spacings[start:start + window_size]
        g = gammas[start:start + window_size]

        # Ratio de espaciamientos consecutivos r_n = min(s_n, s_{n-1}) / max(s_n, s_{n-1})
        s1, s2 = w[:-1], w[1:]
        ratios = np.minimum(s1, s2) / np.maximum(s1, s2)

        # Varianza numérica local aproximada en la ventana
        local_num_var = float(np.var(np.cumsum(w) - np.arange(1, len(w) + 1)))

        records.append({
            "window_start_idx": int(start),
            "mean_gamma": float(np.mean(g)),
            "local_mean": float(np.mean(w)),
            "local_std": float(np.std(w)),
            "local_skew": float(stats.skew(w)),
            "local_kurtosis": float(stats.kurtosis(w)),
            "min_spacing": float(np.min(w)),
            "mean_consecutive_ratio": float(np.mean(ratios)),
            "local_number_variance": local_num_var
        })

    return pd.DataFrame(records)


def detect_spectral_anomalies(windows_df: pd.DataFrame, contamination: float = 0.05):
    """
    Aplica estandarización, proyección PCA 2D, Isolation Forest y Local Outlier Factor (LOF)
    para detectar ventanas anómalas por consenso y candidatos a pares de Lehmer.
    """
    feature_cols = [
        "local_mean", "local_std", "local_skew", "local_kurtosis",
        "min_spacing", "mean_consecutive_ratio", "local_number_variance"
    ]
    X = windows_df[feature_cols].to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    iso = IsolationForest(contamination=contamination, random_state=42)
    iso_preds = iso.fit_predict(X_scaled)
    iso_scores = -iso.score_samples(X_scaled)

    lof = LocalOutlierFactor(n_neighbors=min(15, len(X_scaled) - 1), contamination=contamination)
    lof_preds = lof.fit_predict(X_scaled)
    lof_scores = -lof.negative_outlier_factor_

    df_out = windows_df.copy()
    df_out["pca_1"] = X_pca[:, 0]
    df_out["pca_2"] = X_pca[:, 1]
    df_out["iso_score"] = iso_scores
    df_out["lof_score"] = lof_scores
    df_out["iso_anomaly"] = iso_preds == -1
    df_out["lof_anomaly"] = lof_preds == -1
    df_out["consensus_anomaly"] = df_out["iso_anomaly"] & df_out["lof_anomaly"]
    df_out["lehmer_candidate"] = df_out["min_spacing"] < 0.15

    return df_out, pca.explained_variance_ratio_
