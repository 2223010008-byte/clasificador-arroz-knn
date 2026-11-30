import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Clasificador de Arroz KNN - UNTELS", page_icon="🌾", layout="centered")

# Cargar escalador y modelo óptimo (k=15)
scaler = joblib.load("scaler_arroz.pkl")
modelo = joblib.load("modelo_knn_arroz.pkl")

st.title("🌾 Clasificador de Variedades de Arroz")
st.markdown("**Discriminación entre variedades *Cammeo* y *Osmancik* mediante K-Nearest Neighbor ($k = 15$)**")
st.divider()
st.write("Ingrese los 7 atributos morfológicos del grano de arroz para obtener su clasificación:")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Área (píxeles)", min_value=5000.0, max_value=25000.0, value=15231.0, step=1.0)
    perimetro = st.number_input("Perímetro", min_value=300.0, max_value=650.0, value=525.58, step=0.1)
    eje_mayor = st.number_input("Longitud del eje mayor", min_value=100.0, max_value=300.0, value=229.75, step=0.1)
    eje_menor = st.number_input("Longitud del eje menor", min_value=40.0, max_value=150.0, value=85.09, step=0.1)

with col2:
    excentricidad = st.number_input("Excentricidad", min_value=0.5000, max_value=1.0000, value=0.9289, step=0.001, format="%.4f")
    area_convexa = st.number_input("Área convexa (píxeles)", min_value=5000.0, max_value=25000.0, value=15617.0, step=1.0)
    extension = st.number_input("Extensión", min_value=0.3000, max_value=1.0000, value=0.5729, step=0.001, format="%.4f")

st.write("")
if st.button("Predecir Variedad de Arroz", type="primary", use_container_width=True):
    columnas = list(scaler.feature_names_in_)
    datos_df = pd.DataFrame([[area, perimetro, eje_mayor, eje_menor, excentricidad, area_convexa, extension]], columns=columnas)
    datos_escalados = scaler.transform(datos_df)
    
    prediccion = modelo.predict(datos_escalados)[0]
    probabilidades = modelo.predict_proba(datos_escalados)[0]
    confianza = max(probabilidades) * 100

    st.success(f"### Variedad identificada: **{prediccion}**")
    st.info(f"Nivel de confianza (votación de 15 vecinos cercanos): **{confianza:.2f}%**")
