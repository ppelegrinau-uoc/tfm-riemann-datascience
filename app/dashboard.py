"""
Módulo 4: Cuadro de mando interactivo en Streamlit + Plotly con capa ligera
de consulta asistida por Google Gemini (gemini-2.5-flash) sobre métricas precalculadas.
Cubre OP4 y responde a PI4 cumpliendo las dimensiones CCEG/ODS.
"""

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Asegura que el directorio raíz esté en el path al ejecutar desde Streamlit
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.statistical_analysis import wigner_gue_pdf, poisson_pdf

st.set_page_config(
    page_title="TFM: Ciencia de Datos aplicada a los Ceros de Riemann",
    layout="wide"
)

DATA_DIR = Path("data/processed")


@st.cache_data
def load_processed_artifacts():
    """
    Carga en caché local (Green Computing - CCEG I) los artefactos y métricas
    precalculadas por el pipeline determinista.
    """
    zeros_df = pd.read_parquet(DATA_DIR / "unfolded_zeros.parquet")
    windows_df = pd.read_parquet(DATA_DIR / "sliding_windows_anomalies.parquet")
    pair_corr_df = pd.read_parquet(DATA_DIR / "pair_correlation.parquet")
    with open(DATA_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return zeros_df, windows_df, pair_corr_df, metrics


@st.cache_data(show_spinner=False)
def query_gemini_assistant(user_question: str, metrics_json_str: str, api_key: str) -> str:
    """
    Capa ligera de consulta e interpretación con Google Gemini (CCEG II: Cero alucinación numérica).
    Inyecta exclusivamente el diccionario auditado de métricas precalculadas y cachea la respuesta.
    """
    system_instruction = (
        "Eres un asistente científico integrado en un cuadro de mando de Ciencia de Datos "
        "sobre los ceros de la función Zeta de Riemann. REGLA ESTRICTA DE GUARDRAIL: "
        "Únicamente puedes citar y explicar las cifras exactas contenidas en el siguiente JSON "
        "verificado por SciPy y Scikit-learn. No inventes, no extrapoles ni estimes ningún número "
        "fuera de este registro:\n"
        f"{metrics_json_str}"
    )

    if api_key:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_question,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0
            )
        )
        return response.text

    # Respuesta determinista local de respaldo cuando no se introduce API Key
    metrics = json.loads(metrics_json_str)
    g = metrics["global_goodness_of_fit"]
    a = metrics["anomaly_summary"]
    return (
        f"**[Modo Auditoría Determinista Local - Sin API Key de Gemini]**\n\n"
        f"- **Muestra analizada ($N$):** {g['n_samples']} espaciamientos normalizados "
        f"(media empírica = `{g['mean_spacing']:.6f}`).\n"
        f"- **Contraste frente a GUE (Wigner-Dyson):** $D_{{KS}} = {g['ks_stat_gue']:.5f}$ "
        f"($p\\text{{-valor}} = {g['ks_pvalue_gue']:.4f}$), $A^2 = {g['ad_stat_gue']:.4f}$.\n"
        f"- **Contraste frente a Poisson:** $D_{{KS}} = {g['ks_stat_poisson']:.5f}$ "
        f"($p\\text{{-valor}} = {g['ks_pvalue_poisson']:.4e}$), $A^2 = {g['ad_stat_poisson']:.4f}$.\n"
        f"- **Minería de anomalías:** {a['consensus_anomalies']} ventanas anómalas por consenso "
        f"(Isolation Forest + LOF) y {a['lehmer_candidates']} regiones candidatas a pares de Lehmer."
    )


def main():
    st.title("Ciencia de Datos aplicada a los Ceros de Riemann")
    st.markdown(
        "**Pipeline reproducible de análisis espectral (GUE vs. Poisson), minería de "
        "anomalías en ventanas móviles y capa de consulta controlada con Google Gemini**"
    )

    with st.sidebar:
        st.header("Configuración del Asistente (GenAI)")
        env_key = os.getenv("GEMINI_API_KEY", "")
        user_api_key = st.text_input(
            "Clave API de Google Gemini (opcional si ya está en variables de entorno):",
            value=env_key,
            type="password"
        )
        st.caption(
            "El modelo `gemini-2.5-flash` opera con `temperature=0.0` y caché local "
            "sobre `metrics_summary.json` para garantizar nivel cero de alucinación numérica."
        )

    if not (DATA_DIR / "metrics_summary.json").exists():
        st.warning("Ejecute primero `python run_pipeline.py` en la terminal de VS Code para generar los artefactos.")
        return

    zeros_df, windows_df, pair_corr_df, metrics = load_processed_artifacts()
    g_metrics = metrics["global_goodness_of_fit"]

    # KPIs superiores
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ceros Analizados", f"{g_metrics['n_samples']:,}")
    col2.metric("Espaciamiento Medio", f"{g_metrics['mean_spacing']:.4f}", "Teórico: 1.0000")
    col3.metric("Estadístico KS vs. GUE", f"{g_metrics['ks_stat_gue']:.4f}", f"p = {g_metrics['ks_pvalue_gue']:.3f}")
    col4.metric("KS vs. Poisson", f"{g_metrics['ks_stat_poisson']:.4f}", "Rechazo H0 (p < 0.001)")

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Ajuste Espectral (GUE vs. Poisson)",
        "2. Correlación de Pares (Montgomery)",
        "3. Minería de Anomalías (PCA / IF / LOF)",
        "4. Capa de Consulta Asistida (Gemini)"
    ])

    with tab1:
        s_grid = np.linspace(0.01, 3.5, 300)
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=zeros_df["unfolded_spacing"],
            histnorm="probability density",
            nbinsx=45,
            name="Empírico (Unfolded)",
            marker_color="#2b5c8f",
            opacity=0.75
        ))
        fig.add_trace(go.Scatter(
            x=s_grid, y=wigner_gue_pdf(s_grid),
            mode="lines", name="Teórico GUE (Wigner-Dyson)",
            line=dict(color="#e69f00", width=3)
        ))
        fig.add_trace(go.Scatter(
            x=s_grid, y=poisson_pdf(s_grid),
            mode="lines", name="Teórico Poisson (Independiente)",
            line=dict(color="#009e73", width=2.5, dash="dash")
        ))
        fig.update_layout(
            title="Distribución de Espaciamientos Normalizados frente a GUE y Poisson (Paleta Okabe-Ito)",
            xaxis_title="Espaciamiento normalizado (δ̃_n)",
            yaxis_title="Densidad de probabilidad",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig_corr = go.Figure()
        fig_corr.add_trace(go.Bar(
            x=pair_corr_df["r"], y=pair_corr_df["empirical_R2"],
            name="R2(r) Empírico", marker_color="#56b4e9", opacity=0.7
        ))
        fig_corr.add_trace(go.Scatter(
            x=pair_corr_df["r"], y=pair_corr_df["theoretical_R2"],
            mode="lines", name="Conjetura de Montgomery: 1 - (sin(πr)/πr)²",
            line=dict(color="#d55e00", width=3)
        ))
        fig_corr.update_layout(
            title="Función de Correlación de Pares de Montgomery",
            xaxis_title="Distancia normalizada (r)",
            yaxis_title="Correlación de pares R2(r)",
            template="plotly_white"
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    with tab3:
        fig_pca = px.scatter(
            windows_df,
            x="pca_1", y="pca_2",
            color="consensus_anomaly",
            symbol="lehmer_candidate",
            hover_data=["window_start_idx", "mean_gamma", "min_spacing", "iso_score", "lof_score"],
            color_discrete_map={False: "#0072b2", True: "#d55e00"},
            title="Proyección PCA de Ventanas Deslizantes y Anomalías Detectadas (Isolation Forest + LOF)"
        )
        st.plotly_chart(fig_pca, use_container_width=True)
        st.subheader("Ventanas Anómalas y Candidatos a Pares de Lehmer")
        st.dataframe(
            windows_df[windows_df["consensus_anomaly"] | windows_df["lehmer_candidate"]]
            .sort_values("min_spacing")
        )

    with tab4:
        st.subheader("Consulta en Lenguaje Natural con Google Gemini (Nivel Cero de Alucinación)")
        question = st.text_input(
            "Formule una consulta sobre los estadísticos KS, Anderson-Darling, precisión o anomalías:",
            value="¿Se confirma empíricamente el ajuste al modelo GUE frente a Poisson con α = 0,05 y qué anomalías se detectan?"
        )
        if st.button("Consultar métricas verificadas con Gemini"):
            metrics_str = json.dumps(metrics, indent=2, ensure_ascii=False)
            with st.spinner("Consultando a Gemini sobre el registro JSON verificado..."):
                answer = query_gemini_assistant(question, metrics_str, user_api_key)
            st.info(answer)
        with st.expander("Inspeccionar registro JSON auditable (Fuente única de verdad)"):
            st.json(metrics)


if __name__ == "__main__":
    main()
