"""
Módulo 1: Ingesta de ceros no triviales, experimento de precisión arbitraria (mpmath vs float64)
y transformación de normalización asintótica (unfolding) de Riemann-von Mangoldt.
Cubre OP1 y responde a PI1.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import mpmath as mp


def evaluate_precision_loss_pi1(dps: int = 50) -> pd.DataFrame:
    """
    Cuantifica el error de cancelación catastrófica del estándar IEEE 754 (float64)
    frente a aritmética de precisión arbitraria (mpmath) al calcular diferencias
    de ceros consecutivos a distintas alturas T (PI1).
    """
    mp.mp.dps = dps
    heights = [mp.mpf("1e4"), mp.mpf("1e8"), mp.mpf("1e12"), mp.mpf("1e14"), mp.mpf("1e16")]
    records = []

    for T in heights:
        # Espaciamiento medio teórico a altura T: 2*pi / ln(T / 2*pi)
        theoretical_gap = (2 * mp.pi) / mp.log(T / (2 * mp.pi))
        gamma_n = T
        gamma_next = T + theoretical_gap

        # Diferencia exacta en multiprecisión
        exact_diff = gamma_next - gamma_n

        # Diferencia truncada a IEEE 754 float64
        f64_diff = mp.mpf(float(gamma_next) - float(gamma_n))
        rel_error = float(mp.fabs(exact_diff - f64_diff) / exact_diff)

        records.append({
            "height_T": float(T),
            "theoretical_gap": float(theoretical_gap),
            "float64_diff": float(f64_diff),
            "relative_error_float64": rel_error
        })

    return pd.DataFrame(records)


def riemann_von_mangoldt_unfolding(gammas: np.ndarray) -> np.ndarray:
    """
    Aplica la fórmula asintótica de Riemann-von Mangoldt para reescalar las alturas
    imaginarias gamma_n de modo que el espaciamiento medio local sea unitario (1.0).
    """
    two_pi = 2.0 * np.pi
    ratio = gammas / two_pi
    unfolded_positions = ratio * np.log(ratio) - ratio + 0.875
    unfolded_spacings = np.diff(unfolded_positions)
    return unfolded_spacings


def load_or_generate_dataset(filepath: Path, n_zeros: int = 50000) -> pd.DataFrame:
    """
    Carga un archivo de ceros tabulados (Odlyzko / LMFDB) si está disponible en data/raw/,
    o genera el tramo de control exacto utilizando mpmath.zetazero().
    """
    if filepath.exists():
        raw_values = np.loadtxt(filepath)
        gammas = np.sort(raw_values.flatten())
    else:
        mp.mp.dps = 30
        gammas = np.array([float(mp.im(mp.zetazero(n))) for n in range(1, n_zeros + 1)], dtype=np.float64)

    unfolded_spacings = riemann_von_mangoldt_unfolding(gammas)
    df = pd.DataFrame({
        "zero_index": np.arange(1, len(gammas)),
        "gamma": gammas[:-1],
        "raw_spacing": np.diff(gammas),
        "unfolded_spacing": unfolded_spacings
    })
    return df
