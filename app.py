import streamlit as st
import numpy as np
import pandas as pd
import joblib
# Load model
@st.cache_resource
def load_models():
    model = joblib.load("Knn_Train_Model.pkl")
    scaler = joblib.load("scaler.pkl")
    country_encoder = joblib.load("country_encoder.pkl")
    performance_encoder = joblib.load("performance_encoder.pkl")
    return model,scaler,country_encoder,performance_encoder
model,scaler,country_encoder,performance_encoder = load_models()


st.set_page_config(page_title="Country Performance Prediction", page_icon="📊")

st.title("🌍 Country Performance Prediction")
st.write("Enter country details below.")

# ===================== INPUTS ======================
col1, col2 = st.columns(2)
with col1:
    country = st.number_input("Country Code", 0,100,18)

    gdp = st.number_input("GDP (Billion USD)", 1000,50000,15000)

    population = st.number_input("Population (Million)", 10,1500,200)

    literacy = st.slider("Literacy Rate", 0,100,80)
with col2:

    life = st.slider("Life Expectancy", 40,90,70)

    internet = st.slider("Internet Users (%)",0,100,50)
    

    inflation = st.number_input("Inflation", 0.0,20.0,5.0)

    unemployment = st.number_input("Unemployment", 0.0,40.0,30.0)

# ===================== PREDICT ======================

if st.button("Predict"):
    data = np.array([[country,gdp,population,literacy,life,internet,inflation,unemployment]])
    data_scaled = scaler.transform(data)
    pred = model.predict(data_scaled)[0]
    label = performance_encoder.inverse_transform([[pred]])[0]
    if label == "High":
        st.success(f"predicted performance : {label}")
    elif label == "Low":
        st.error(f"predicted performance :{label}")
    else:
        st.warning(f"predicted performance :{label}")


    