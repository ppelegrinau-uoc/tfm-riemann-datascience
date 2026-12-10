"""
Orquestador principal del pipeline reproducible (CRISP-DM).
Ejecuta OP1, OP2, OP3 y genera los artefactos verificados para OP4.
"""

import json
from pathlib import Path
import numpy as np

from src.ingestion_unfolding import (
    evaluate_precision_loss_pi1,
    load_or_generate_dataset
)
from src.statistical_analysis import (
    evaluate_goodness_of_fit,
    compute_empirical_pair_correlation
)
from src.anomaly_detection import (
    extract_sliding_window_features,
    detect_spectral_anomalies
)


def main():
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Ejecutando experimento de multiprecisión (PI1) e ingesta/unfolding (OP1)...")
    pi1_df = evaluate_precision_loss_pi1(dps=50)
    pi1_df.to_csv(output_dir / "pi1_precision_benchmark.csv", index=False)

    # Carga de tabla masiva si existe en data/raw/odlyzko_zeros.txt o generación con mpmath
    raw_file = Path("data/raw/odlyzko_zeros.txt")
    zeros_df = load_or_generate_dataset(filepath=raw_file, n_zeros=500)
    zeros_df.to_parquet(output_dir / "unfolded_zeros.parquet", index=False)

    print("[2/4] Ejecutando contrastes de bondad de ajuste GUE vs. Poisson (OP2 / PI2)...")
    spacings = zeros_df["unfolded_spacing"].to_numpy()
    global_gof = evaluate_goodness_of_fit(spacings)

    # Evaluación evolutiva por tramos de altura T (PI2)
    mid = len(spacings) // 2
    regime_low_gof = evaluate_goodness_of_fit(spacings[:mid])
    regime_high_gof = evaluate_goodness_of_fit(spacings[mid:])

    unfolded_pos = np.cumsum(spacings)
    pair_corr_df = compute_empirical_pair_correlation(unfolded_pos, r_max=3.0, n_bins=45)
    pair_corr_df.to_parquet(output_dir / "pair_correlation.parquet", index=False)

    print("[3/4] Ejecutando minería de anomalías en ventanas deslizantes (OP3 / PI3)...")
    windows_df = extract_sliding_window_features(zeros_df, window_size=20, step=5)
    anomalies_df, pca_var = detect_spectral_anomalies(windows_df, contamination=0.05)
    anomalies_df.to_parquet(output_dir / "sliding_windows_anomalies.parquet", index=False)

    print("[4/4] Consolidando registro auditable de métricas para la capa GenAI (OP4 / PI4)...")
    summary_payload = {
        "pi1_precision_benchmark": pi1_df.to_dict(orient="records"),
        "global_goodness_of_fit": global_gof,
        "pi2_height_evolution": {
            "low_T_regime": regime_low_gof,
            "high_T_regime": regime_high_gof
        },
        "anomaly_summary": {
            "total_windows": int(len(anomalies_df)),
            "isolation_forest_anomalies": int(anomalies_df["iso_anomaly"].sum()),
            "lof_anomalies": int(anomalies_df["lof_anomaly"].sum()),
            "consensus_anomalies": int(anomalies_df["consensus_anomaly"].sum()),
            "lehmer_candidates": int(anomalies_df["lehmer_candidate"].sum()),
            "pca_explained_variance_2d": float(np.sum(pca_var))
        }
    }

    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print("Pipeline completado con éxito. Artefactos exportados en 'data/processed/'.")


if __name__ == "__main__":
    main()
