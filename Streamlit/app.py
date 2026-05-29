"""
Proyecto Final - Ciencia de Datos
Aplicación interactiva en Streamlit para el análisis de salarios en el
sector de Tecnología de la Información (TI).

Permite cargar un dataset, realizar exploración inicial, análisis estadístico
y visualización interactiva de la información.

Autor: Robin Zambrano - @robinzz94
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# Configuración general de la página
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Análisis de Salarios en TI",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).parent / "data" / "it_salaries.csv"

# Diccionario de etiquetas legibles para columnas codificadas
EXP_LABELS = {
    "Junior": "Junior",
    "Mid": "Intermedio",
    "Senior": "Senior",
    "Lead": "Lead / Líder",
}
SIZE_LABELS = {"S": "Pequeña", "M": "Mediana", "L": "Grande"}
REMOTE_LABELS = {0: "Presencial", 50: "Híbrido", 100: "Remoto"}


# ----------------------------------------------------------------------------
# Carga de datos (con caché para mejorar el rendimiento)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cargar_datos(fuente) -> pd.DataFrame:
    """Carga un CSV desde una ruta o un archivo subido."""
    df = pd.read_csv(fuente)
    return df


def preparar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Crea columnas auxiliares legibles sin alterar las originales."""
    df = df.copy()
    if "experience_level" in df.columns:
        df["nivel_experiencia"] = df["experience_level"].map(EXP_LABELS).fillna(
            df["experience_level"]
        )
    if "company_size" in df.columns:
        df["tamano_empresa"] = df["company_size"].map(SIZE_LABELS).fillna(
            df["company_size"]
        )
    if "remote_ratio" in df.columns:
        df["modalidad"] = df["remote_ratio"].map(REMOTE_LABELS).fillna(
            df["remote_ratio"].astype(str)
        )
    return df


# ----------------------------------------------------------------------------
# Barra lateral: fuente de datos y filtros
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuración")
st.sidebar.markdown("Carga tu propio dataset o usa el de ejemplo incluido.")

archivo = st.sidebar.file_uploader(
    "Sube un archivo CSV", type=["csv"], help="El dataset debe tener columnas similares al de ejemplo."
)

if archivo is not None:
    df_raw = cargar_datos(archivo)
    st.sidebar.success("Dataset cargado por el usuario.")
elif DATA_PATH.exists():
    df_raw = cargar_datos(DATA_PATH)
    st.sidebar.info("Usando dataset de ejemplo: salarios en TI.")
else:
    st.error("No se encontró ningún dataset. Sube un archivo CSV para continuar.")
    st.stop()

df = preparar_datos(df_raw)

# --- Filtros interactivos (solo si las columnas existen) ---
st.sidebar.markdown("---")
st.sidebar.subheader("🔎 Filtros")
df_filtrado = df.copy()

if "job_title" in df.columns:
    puestos = sorted(df["job_title"].dropna().unique())
    sel_puestos = st.sidebar.multiselect("Puesto de trabajo", puestos, default=puestos)
    df_filtrado = df_filtrado[df_filtrado["job_title"].isin(sel_puestos)]

if "nivel_experiencia" in df.columns:
    niveles = sorted(df["nivel_experiencia"].dropna().unique())
    sel_niveles = st.sidebar.multiselect("Nivel de experiencia", niveles, default=niveles)
    df_filtrado = df_filtrado[df_filtrado["nivel_experiencia"].isin(sel_niveles)]

if "salary_usd" in df.columns:
    smin, smax = int(df["salary_usd"].min()), int(df["salary_usd"].max())
    rango = st.sidebar.slider("Rango salarial (USD)", smin, smax, (smin, smax), step=1000)
    df_filtrado = df_filtrado[
        df_filtrado["salary_usd"].between(rango[0], rango[1])
    ]

st.sidebar.caption(f"Registros tras filtrar: {len(df_filtrado):,}")

# ----------------------------------------------------------------------------
# Encabezado
# ----------------------------------------------------------------------------
st.title("💻 Análisis de Salarios en Tecnología de la Información")
st.markdown(
    "Aplicación de **Ciencia de Datos** para explorar, analizar y visualizar "
    "salarios del sector TI. Proyecto final integrador desarrollado en Streamlit."
)

# ----------------------------------------------------------------------------
# Pestañas principales
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📄 Datos", "🔍 Exploración", "📊 Análisis", "📈 Visualización"]
)

# --- TAB 1: Datos -----------------------------------------------------------
with tab1:
    st.subheader("Vista general del dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filas", f"{df_filtrado.shape[0]:,}")
    c2.metric("Columnas", df_filtrado.shape[1])
    if "salary_usd" in df_filtrado.columns and len(df_filtrado):
        c3.metric("Salario medio", f"${df_filtrado['salary_usd'].mean():,.0f}")
        c4.metric("Salario máximo", f"${df_filtrado['salary_usd'].max():,.0f}")

    st.dataframe(df_filtrado, use_container_width=True, height=400)

    # Descargar datos filtrados
    csv_buffer = df_filtrado.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar datos filtrados (CSV)",
        data=csv_buffer,
        file_name="datos_filtrados.csv",
        mime="text/csv",
    )

# --- TAB 2: Exploración -----------------------------------------------------
with tab2:
    st.subheader("Exploración inicial de los datos (EDA)")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Tipos de datos**")
        tipos = pd.DataFrame(
            {"Columna": df_filtrado.columns, "Tipo": df_filtrado.dtypes.astype(str).values}
        )
        st.dataframe(tipos, use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**Valores nulos por columna**")
        nulos = df_filtrado.isna().sum().reset_index()
        nulos.columns = ["Columna", "Nulos"]
        st.dataframe(nulos, use_container_width=True, hide_index=True)

    st.markdown("**Estadísticos descriptivos (variables numéricas)**")
    num_df = df_filtrado.select_dtypes(include=np.number)
    if not num_df.empty:
        st.dataframe(num_df.describe().T, use_container_width=True)
    else:
        st.info("No hay variables numéricas para describir.")

    with st.expander("ℹ️ Información detallada (df.info)"):
        buffer = io.StringIO()
        df_filtrado.info(buf=buffer)
        st.text(buffer.getvalue())

# --- TAB 3: Análisis --------------------------------------------------------
with tab3:
    st.subheader("Análisis estadístico")

    if "salary_usd" in df_filtrado.columns and len(df_filtrado):
        # Salario promedio por puesto
        if "job_title" in df_filtrado.columns:
            st.markdown("**Salario promedio por puesto de trabajo**")
            por_puesto = (
                df_filtrado.groupby("job_title")["salary_usd"]
                .agg(["mean", "median", "count"])
                .rename(columns={"mean": "Media", "median": "Mediana", "count": "N"})
                .sort_values("Media", ascending=False)
            )
            por_puesto_fmt = por_puesto.copy()
            por_puesto_fmt["Media"] = por_puesto_fmt["Media"].map("${:,.0f}".format)
            por_puesto_fmt["Mediana"] = por_puesto_fmt["Mediana"].map("${:,.0f}".format)
            st.dataframe(por_puesto_fmt, use_container_width=True)

        # Salario por nivel de experiencia
        if "nivel_experiencia" in df_filtrado.columns:
            st.markdown("**Salario promedio por nivel de experiencia**")
            por_nivel = (
                df_filtrado.groupby("nivel_experiencia")["salary_usd"]
                .mean()
                .sort_values(ascending=False)
            )
            st.bar_chart(por_nivel)

        # Correlaciones
        num_df = df_filtrado.select_dtypes(include=np.number)
        if num_df.shape[1] >= 2:
            st.markdown("**Matriz de correlación (variables numéricas)**")
            corr = num_df.corr(numeric_only=True)
            fig_corr = px.imshow(
                corr, text_auto=".2f", aspect="auto",
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            )
            st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("El análisis salarial requiere la columna 'salary_usd'.")

# --- TAB 4: Visualización ---------------------------------------------------
with tab4:
    st.subheader("Visualización interactiva")

    num_cols = df_filtrado.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df_filtrado.select_dtypes(exclude=np.number).columns.tolist()

    tipo_grafico = st.selectbox(
        "Tipo de gráfico",
        ["Histograma", "Boxplot", "Dispersión", "Barras", "Pastel"],
    )

    if tipo_grafico == "Histograma" and num_cols:
        col = st.selectbox("Variable numérica", num_cols, key="hist")
        color = st.selectbox("Color por (opcional)", ["(ninguno)"] + cat_cols, key="hist_c")
        fig = px.histogram(
            df_filtrado, x=col, nbins=30,
            color=None if color == "(ninguno)" else color, marginal="box",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif tipo_grafico == "Boxplot" and num_cols:
        col = st.selectbox("Variable numérica", num_cols, key="box")
        grupo = st.selectbox("Agrupar por (opcional)", ["(ninguno)"] + cat_cols, key="box_g")
        fig = px.box(df_filtrado, y=col, x=None if grupo == "(ninguno)" else grupo,
                     color=None if grupo == "(ninguno)" else grupo)
        st.plotly_chart(fig, use_container_width=True)

    elif tipo_grafico == "Dispersión" and len(num_cols) >= 2:
        x = st.selectbox("Eje X", num_cols, key="sx")
        y = st.selectbox("Eje Y", num_cols, index=1, key="sy")
        color = st.selectbox("Color por (opcional)", ["(ninguno)"] + cat_cols, key="sc")
        fig = px.scatter(
            df_filtrado, x=x, y=y,
            color=None if color == "(ninguno)" else color,
            trendline="ols", opacity=0.7,
        )
        st.plotly_chart(fig, use_container_width=True)

    elif tipo_grafico == "Barras" and cat_cols:
        col = st.selectbox("Variable categórica", cat_cols, key="bar")
        conteo = df_filtrado[col].value_counts().reset_index()
        conteo.columns = [col, "Frecuencia"]
        fig = px.bar(conteo, x=col, y="Frecuencia", color=col)
        st.plotly_chart(fig, use_container_width=True)

    elif tipo_grafico == "Pastel" and cat_cols:
        col = st.selectbox("Variable categórica", cat_cols, key="pie")
        conteo = df_filtrado[col].value_counts().reset_index()
        conteo.columns = [col, "Frecuencia"]
        fig = px.pie(conteo, names=col, values="Frecuencia", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No hay columnas suficientes para este tipo de gráfico.")

# ----------------------------------------------------------------------------
st.markdown("---")
st.caption("Proyecto Final de Paradigmas De Programación Para Inteligencia Artificial Y Análisis De Datos · Desarrollado con Streamlit · Dominio: Tecnología de la Información")
