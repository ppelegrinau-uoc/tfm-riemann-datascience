# Ciencia de Datos aplicada a los ceros de Riemann

**Análisis estadístico computacional, verificación espectral y detección de anomalías mediante un _pipeline_ reproducible con capa de consulta asistida por Google Gemini.**

- **Autor:** Patrick Pelegrina Cuen
- **Programa:** Máster de Formación Permanente en Inteligencia de Negocio y Big Data Analytics (Universitat Oberta de Catalunya — UOC)
- **Asignatura:** B0.488 — Trabajo Final de Máster (Big Data)
- **Tutora de TF:** Alba Argüelles Folgueira | **PRA:** Ivan Pisa Dacosta

---

## 1. Descripción del proyecto

Este repositorio contiene la implementación modular y reproducible bajo metodología **CRISP-DM** para el estudio empírico de los ceros no triviales ($\rho_n = 1/2 + i\gamma_n$) de la función Zeta de Riemann. El sistema cubre los cuatro objetivos parciales del TFM:

1. **OP1 — Ingesta, multiprecisión y normalización (_Unfolding_):** Evalúa la cancelación catastrófica de `float64` frente a aritmética de precisión arbitraria (`mpmath`, 50 dígitos decimales) a grandes alturas $T$ y transforma las alturas brutas en espaciamientos normalizados $\tilde{\delta}_n$ de media unitaria mediante la fórmula de Riemann-von Mangoldt.
2. **OP2 — Modelado estadístico y convergencia asintótica:** Contrasta la distribución empírica de espaciamientos frente a los modelos teóricos **GUE (Wigner-Dyson)** y **Poisson** mediante los tests no paramétricos de Kolmogorov-Smirnov ($D_{KS}$) y Anderson-Darling ($A^2$), evaluando la convergencia por tramos de altura $T$ y la correlación de pares de **Montgomery** $R_2(r)$.
3. **OP3 — Minería de anomalías en ventanas deslizantes:** Extrae 7 descriptores estadísticos sobre ventanas móviles ($W = 20$, paso $S = 5$), proyecta la matriz estandarizada mediante **PCA** y combina **Isolation Forest** y **Local Outlier Factor (LOF)** para detectar anomalías por consenso y regiones candidatas a **pares de Lehmer** ($\tilde{\delta}_{\min} < 0.15$).
4. **OP4 — Visualización interactiva y capa de consulta controlada (GenAI):** Despliega un cuadro de mando en **Streamlit + Plotly** con paleta accesible _Okabe-Ito_, caché local (`@st.cache_data`) y un asistente basado en **Google Gemini (`gemini-2.5-flash`)** configurado a `temperature=0.0` bajo una arquitectura de recuperación estructurada (_RAG estructurado_) que consume exclusivamente el registro verificado `metrics_summary.json` para garantizar nivel cero de alucinación numérica.

---

## 2. Resumen de resultados verificados (`data/processed/metrics_summary.json`)

Resultados obtenidos sobre una muestra real de $N = 349.524$ espaciamientos normalizados ($349.525$ ceros no triviales consecutivos):

| Dimensión / Métrica                        | Valor obtenido                          | Interpretación                                                                                                                    |
| :----------------------------------------- | :-------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| Precisión `float64` en $T = 10^{16}$ (PI1) | Error relativo = 100 %                  | Colapso total por cancelación catastrófica; justifica el preprocesamiento en `mpmath`.                                            |
| Espaciamiento medio normalizado            | $\bar{\tilde{\delta}} = 0.999999$       | Estacionariedad unitaria validada ($\mathbb{E}[\tilde{\delta}_n] = 1$).                                                           |
| Ajuste global vs. Poisson                  | $D_{KS} = 0.295114$; $A^2 = 56399.82$   | Rechazo categórico de independencia ($p = 0.0 < 0.05$).                                                                           |
| Ajuste global vs. GUE (Wigner-Dyson)       | $D_{KS} = 0.016165$; $A^2 = 254.95$     | Discrepancia más de 18 veces inferior a Poisson; confirma repulsión de niveles.                                                   |
| Evolución _low_ $T$ a _high_ $T$ (PI2)     | $D_{KS}: 0.01800 \to 0.01448$ (-19,5 %) | Reducción simultánea de $A^2$ en un -32,0 %, confirmando convergencia asintótica a GUE.                                           |
| Minería de anomalías (PI3)                 | 832 consenso; 3.744 Lehmer              | Sobre 69.901 ventanas (PCA 2D explica el 68,02 % de varianza). Caso extremo: $\tilde{\delta}_{\min} = 0.0219$ en ventana `19047`. |

---

## 3. Estructura del repositorio

```text
tfm-riemann-datascience/
├── app/
│   └── dashboard.py              # OP4: Cuadro de mando Streamlit + Plotly + Google Gemini
├── data/
│   ├── raw/                      # (Opcional) Tablas brutas de Odlyzko / LMFDB (.txt)
│   └── processed/                # Artefactos precalculados (.parquet, .csv y metrics_summary.json)
├── src/
│   ├── __init__.py
│   ├── ingestion_unfolding.py    # OP1 / PI1: Benchmark mpmath vs float64, ingesta y unfolding
│   ├── statistical_analysis.py   # OP2 / PI2: Densidades GUE/Poisson, KS, AD y correlación de Montgomery
│   └── anomaly_detection.py      # OP3 / PI3: Ventanas deslizantes, PCA, Isolation Forest y LOF
├── run_pipeline.py               # Orquestador reproducible extremo a extremo (CRISP-DM)
├── requirements.txt              # Dependencias de Python
├── .gitignore                    # Exclusión de entornos virtuales y claves privadas
└── README.md                     # Documentación de despliegue y auditoría
```
