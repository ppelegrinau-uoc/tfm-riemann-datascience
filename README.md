# Ciencia de Datos aplicada a los ceros de Riemann

**Análisis estadístico computacional, verificación espectral y detección de anomalías mediante un _pipeline_ reproducible con capa de consulta asistida por Google Gemini.**

- **Autor:** Patrick Pelegrina Cuen

- **Programa:** Máster de Formación Permanente en Inteligencia de Negocio y Big Data Analytics (Universitat Oberta de Catalunya — UOC)

- **Asignatura:** B0.488 — Trabajo Final de Máster (Big Data)

- **Tutora de TF:** Alba Argüelles Folgueira | **PRA:** Ivan Pisa Dacosta

---

## 1. Descripción del proyecto

Este repositorio contiene la implementación modular y reproducible bajo metodología **CRISP-DM** para el estudio empírico de los ceros no triviales ($\rho_n = \frac{1}{2} + i\gamma_n$) de la función Zeta de Riemann. El sistema cubre los cuatro objetivos parciales del TFM:

1. **OP1 — Ingesta, multiprecisión y normalización (_Unfolding_):** Evalúa la cancelación catastrófica de `float64` frente a aritmética de precisión arbitraria (`mpmath`, 50 dígitos decimales) a grandes alturas $T$ y transforma las alturas brutas en espaciamientos normalizados $\tilde{\delta}_n$ de media unitaria mediante la fórmula de Riemann-von Mangoldt.

2. **OP2 — Modelado estadístico y convergencia asintótica:** Contrasta la distribución empírica de espaciamientos frente a los modelos teóricos **GUE (Wigner-Dyson)** y **Poisson** mediante los tests no paramétricos de Kolmogorov-Smirnov ($D_{KS}$) y Anderson-Darling ($A^2$), evaluando la convergencia por tramos de altura $T$ y la correlación de pares de **Montgomery** $R_2(r)$.

3. **OP3 — Minería de anomalías en ventanas deslizantes:** Extrae 7 descriptores estadísticos sobre ventanas móviles ($W = 20$, paso $S = 5$), proyecta la matriz estandarizada mediante **PCA** y combina **Isolation Forest** y **Local Outlier Factor (LOF)** para detectar anomalías por consenso y regiones candidatas a **pares de Lehmer** ($\tilde{\delta}_{\min} < 0{,}15$).

4. **OP4 — Visualización interactiva y capa de consulta controlada (GenAI):** Despliega un cuadro de mando en **Streamlit + Plotly** con paleta accesible _Okabe-Ito_, caché local (`@st.cache_data`) y un asistente basado en **Google Gemini (`gemini-2.5-flash`)** configurado a `temperature=0.0` bajo una arquitectura de recuperación estructurada (_RAG estructurado_) que consume exclusivamente el registro verificado `metrics_summary.json` para garantizar nivel cero de alucinación numérica.

---

## 2. Resumen de resultados verificados (`data/processed/metrics_summary.json`)

Resultados obtenidos sobre una muestra real de $N = 349.524$ espaciamientos normalizados ($349.525$ ceros no triviales consecutivos):

| Dimensión / Métrica | Valor obtenido | Interpretación |

| :--- | :--- | :--- |

| Precisión `float64` en $T = 10^{16}$ (PI1) | Error relativo $= 100\,\%$ | Colapso total por cancelación catastrófica; justifica el preprocesamiento en `mpmath`. |

| Espaciamiento medio normalizado | $\bar{\tilde{\delta}} = 0{,}999999$ | Estacionariedad unitaria validada ($\mathbb{E}[\tilde{\delta}_n] = 1$). |

| Ajuste global vs. Poisson | $D_{KS} = 0{,}295114$; $A^2 = 56.399{,}82$ | Rechazo categórico de independencia ($p = 0{,}0 < 0{,}05$). |

| Ajuste global vs. GUE (Wigner-Dyson) | $D_{KS} = 0{,}016165$; $A^2 = 254{,}95$ | Discrepancia más de 18 veces inferior a Poisson; confirma repulsión de niveles. |

| Evolución _low_ $T$ $\to$ _high_ $T$ (PI2) | $D_{KS}: 0{,}01800 \to 0{,}01448$ ($-19{,}5\,\%$) | Reducción simultánea de $A^2$ en un $-32{,}0\,\%$, confirmando convergencia asintótica a GUE. |

| Minería de anomalías (PI3) | $832$ consenso; $3.744$ Lehmer | Sobre $69.901$ ventanas (PCA 2D explica el $68{,}02\,\%$ de varianza). Caso extremo: $\tilde{\delta}_{\min} = 0{,}0219$ en ventana `19047`. |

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

---

## 4. Requisitos e instalación paso a paso

### Requisitos previos

- **Python 3.11 o superior**

- **Git**

### 1. Clonar el repositorio

```bash

git clone https://github.com/<tu-usuario-github>/tfm-riemann-datascience.git

cd tfm-riemann-datascience

```

### 2. Crear y activar el entorno virtual

- **En Windows (PowerShell):**

```powershell

python -m venv .venv

.\.venv\Scripts\Activate.ps1

```

_(Si PowerShell bloquea scripts locales, ejecutar primero: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)_

- **En macOS / Linux:**

```bash

python3 -m venv .venv

source .venv/bin/activate

```

### 3. Instalar las dependencias

```bash

python -m pip install --upgrade pip

pip install -r requirements.txt

```

---

## 5. Ejecución y auditoría del proyecto

### Opción A: Lanzar directamente el cuadro de mando interactivo (recomendado para evaluación rápida)

El repositorio incluye los artefactos procesados en `data/processed/`, por lo que el _dashboard_ puede explorarse de inmediato sin esperar a recomputar el _dataset_:

```bash

streamlit run app/dashboard.py

```

La aplicación se abrirá automáticamente en `http://localhost:8501`.

### Opción B: Re-ejecutar el _pipeline_ analítico completo desde cero

Para reproducir toda la cadena de cálculo (Fases 1 a 3 de CRISP-DM) y regenerar los ficheros en `data/processed/`:

```bash

python run_pipeline.py

```

> **Nota sobre los datos de entrada:** Si existe un fichero tabulado en `data/raw/odlyzko_zeros.txt` (tablas públicas de Odlyzko / LMFDB con una altura $\gamma_n$ por línea), el _pipeline_ lo ingiere automáticamente. Si el fichero no está presente, `src/ingestion_unfolding.py` activa automáticamente el generador determinista de respaldo mediante `mpmath.zetazero()` (tramo de control exacto de 500 ceros) para garantizar la ejecutabilidad universal.

---

## 6. Configuración del asistente con Google Gemini (OP4 / PI4)

El cuadro de mando soporta dos modos de funcionamiento en la **Pestaña 4**:

1. **Modo Google Gemini (`gemini-2.5-flash`):**
   - Obtén una clave gratuita en [Google AI Studio](https://aistudio.google.com/).

   - Introdúcela directamente en el campo **"Clave API de Google Gemini"** de la barra lateral izquierda de Streamlit, o defínela como variable de entorno antes de lanzar el _dashboard_:
     - **Windows (PowerShell):** `$env:GEMINI_API_KEY="TU_CLAVE_AQUI"`

     - **macOS / Linux:** `export GEMINI_API_KEY="TU_CLAVE_AQUI"`

   - El modelo opera con `temperature=0.0`, caché local y barrera estricta sobre `metrics_summary.json`.

2. **Modo Auditoría Determinista Local (sin clave API):**
   - Si se deja el campo de la clave vacío, el sistema ofrece automáticamente un resumen determinista estructurado directamente desde `metrics_summary.json`, permitiendo evaluar la aplicación sin depender de credenciales externas.

---

## 7. Compromiso ético, sostenibilidad y licencia (CCEG / ODS)

- **Sostenibilidad (_Green Computing_, ODS 9 y 12):** Reutilización de tablas verificadas, cálculo vectorizado con `NumPy`, almacenamiento columnar comprimido en `Apache Parquet` y caché local (`@st.cache_data`) para minimizar el consumo energético y las llamadas a la API.

- **Integridad científica y _Open Science_ (ODS 4):** Código modular abierto, separación estricta entre motor matemático determinista y modelo generativo (nivel nulo de alucinación numérica), y registro JSON auditable en pantalla.

- **Accesibilidad visual (ODS 10):** Gráficas de Plotly diseñadas con la paleta científica _Okabe-Ito_ (_colorblind-safe_).

**Licencia:** Este trabajo se distribuye bajo licencia _Creative Commons Reconocimiento-NoComercial-SinObraDerivada 3.0 España (CC BY-NC-ND 3.0 ES)_ con fines académicos y de auditoría científica.
