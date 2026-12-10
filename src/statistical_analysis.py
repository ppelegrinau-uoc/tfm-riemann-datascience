"""
Módulo 2: Modelado estadístico de espaciamientos, contrastes de bondad de ajuste
(Kolmogorov-Smirnov y Anderson-Darling) frente a GUE y Poisson, y correlación de pares.
Cubre OP2 y responde a PI2.
"""

import numpy as np
import pandas as pd
from scipy import stats, integrate


def wigner_gue_pdf(s: np.ndarray) -> np.ndarray:
    """
    Función de densidad de probabilidad (PDF) de la aproximación de Wigner surmise
    para el Ensamble Unitario Gaussiano (GUE, beta = 2):
    p(s) = (32 / pi^2) * s^2 * exp(-4 * s^2 / pi)
    """
    s = np.asarray(s, dtype=np.float64)
    return (32.0 / (np.pi ** 2)) * (s ** 2) * np.exp((-4.0 * (s ** 2)) / np.pi)


def wigner_gue_cdf(s: np.ndarray) -> np.ndarray:
    """
    Función de distribución acumulada (CDF) numérica para el modelo GUE.
    """
    s_arr = np.atleast_1d(np.asarray(s, dtype=np.float64))
    cdf_vals = np.zeros_like(s_arr)
    for idx, val in enumerate(s_arr):
        if val <= 0:
            cdf_vals[idx] = 0.0
        else:
            res, _ = integrate.quad(lambda x: (32.0 / (np.pi ** 2)) * (x ** 2) * np.exp((-4.0 * (x ** 2)) / np.pi), 0.0, val)
            cdf_vals[idx] = np.clip(res, 0.0, 1.0)
    return cdf_vals if s_arr.ndim > 0 else float(cdf_vals[0])


def poisson_pdf(s: np.ndarray) -> np.ndarray:
    """
    PDF de una secuencia aleatoria independiente de Poisson: p(s) = exp(-s).
    """
    return np.exp(-np.asarray(s, dtype=np.float64))


def compute_anderson_darling_stat(samples: np.ndarray, cdf_func) -> float:
    """
    Calcula el estadístico A^2 de Anderson-Darling frente a una CDF teórica arbitraria.
    """
    x = np.sort(samples)
    n = len(x)
    u = np.clip(cdf_func(x), 1e-12, 1.0 - 1e-12)
    i = np.arange(1, n + 1)
    s_term = np.sum(((2 * i - 1) / n) * (np.log(u) + np.log(1.0 - u[::-1])))
    return float(-n - s_term)


def evaluate_goodness_of_fit(spacings: np.ndarray) -> dict:
    """
    Ejecuta los tests de Kolmogorov-Smirnov y Anderson-Darling comparando la muestra
    empírica frente a GUE y frente a Poisson (con alfa = 0.05).
    """
    ks_gue = stats.kstest(spacings, wigner_gue_cdf)
    ks_poisson = stats.kstest(spacings, "expon")

    ad_gue = compute_anderson_darling_stat(spacings, wigner_gue_cdf)
    ad_poisson = compute_anderson_darling_stat(spacings, stats.expon.cdf)

    return {
        "n_samples": int(len(spacings)),
        "mean_spacing": float(np.mean(spacings)),
        "std_spacing": float(np.std(spacings)),
        "skewness": float(stats.skew(spacings)),
        "kurtosis": float(stats.kurtosis(spacings)),
        "ks_stat_gue": float(ks_gue.statistic),
        "ks_pvalue_gue": float(ks_gue.pvalue),
        "ad_stat_gue": float(ad_gue),
        "ks_stat_poisson": float(ks_poisson.statistic),
        "ks_pvalue_poisson": float(ks_poisson.pvalue),
        "ad_stat_poisson": float(ad_poisson)
    }


def compute_empirical_pair_correlation(unfolded_pos: np.ndarray, r_max: float = 3.0, n_bins: int = 45) -> pd.DataFrame:
    """
    Calcula la correlación de pares empírica R2(r) y la compara con la predicción
    de la Conjetura de Montgomery: 1 - (sin(pi*r) / (pi*r))^2.
    """
    diffs = []
    n = len(unfolded_pos)
    for i in range(n):
        j = i + 1
        while j < n and (unfolded_pos[j] - unfolded_pos[i]) <= r_max:
            diffs.append(unfolded_pos[j] - unfolded_pos[i])
            j += 1

    diffs = np.array(diffs, dtype=np.float64)
    hist, bin_edges = np.histogram(diffs, bins=n_bins, range=(0.01, r_max))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width = bin_edges[1] - bin_edges[0]

    empirical_r2 = hist / (n * bin_width)
    theoretical_r2 = 1.0 - (np.sin(np.pi * bin_centers) / (np.pi * bin_centers)) ** 2

    return pd.DataFrame({
        "r": bin_centers,
        "empirical_R2": empirical_r2,
        "theoretical_R2": theoretical_r2
    })
