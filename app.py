from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predicción MPG", layout="centered")
st.title("Predicción MPG")
st.write("Estimación del rendimiento de un automóvil en millas por galón.")

@st.cache_resource
def cargar_archivos():
    carpeta = Path(__file__).resolve().parent
    pipeline = joblib.load(carpeta / "pipeline.joblib")
    configuracion = json.loads((carpeta / "configuracion.json").read_text(encoding="utf-8"))
    return pipeline, configuracion

try:
    pipeline, configuracion = cargar_archivos()
except (FileNotFoundError, ImportError, ValueError) as error:
    st.error("No se pudieron cargar los archivos. Revisa los .joblib y requirements.txt.")
    st.stop()

with st.form("datos_auto"):
    izquierda, derecha = st.columns(2)
    with izquierda:
        horsepower = st.number_input("Potencia (horsepower, hp)", min_value=1.0, value=100.0, step=1.0)
        sin_potencia = st.checkbox("No conozco la potencia")
        weight = st.number_input("Peso (weight, libras)", min_value=1.0, value=2800.0, step=10.0)
        acceleration = st.number_input("Tiempo de 0 a 60 mph (acceleration, segundos)", min_value=0.1, value=15.0, step=0.1)
    with derecha:
        year_min, year_max = configuracion["anios"]
        anio = st.number_input("Año del modelo", min_value=year_min, max_value=year_max, value=1976, step=1)
        opciones = configuracion["origenes"]
        etiquetas = {"europe": "Europa", "japan": "Japón", "usa": "Estados Unidos"}
        origin = st.selectbox("Origen", opciones, format_func=lambda valor: etiquetas.get(valor, valor))
    calcular = st.form_submit_button("Calcular")

if calcular:
    entrada = pd.DataFrame([{
        "horsepower": np.nan if sin_potencia else horsepower,
        "weight": weight,
        "acceleration": acceleration,
        "model_year": int(anio) - 1900,
        "origin": origin
    }])
    prediccion = float(pipeline.predict(entrada)[0])
    st.metric("Rendimiento estimado", f"{prediccion:.2f} mpg")
    if sin_potencia:
        st.caption("La potencia faltante se estimó con KNNImputer.")
    st.caption(f"Modelo: {configuracion['modelo']}")
