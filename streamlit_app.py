"""
streamlit_app.py
-----------------
Smart Crop Recommendation System - Streamlit Version
"""

import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Smart Crop Recommendation System",
    page_icon="🌱",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

CROP_INFO = {
    "rice": {"season": "Kharif (Jun-Nov)", "water": "High (flooded fields)", "yield": "3.5-6 t/ha",
              "fertilizer": "Urea + DAP + MOP (split N application)"},
    "maize": {"season": "Kharif/Rabi", "water": "Moderate", "yield": "2.5-5 t/ha",
              "fertilizer": "NPK 120:60:40 kg/ha"},
    "chickpea": {"season": "Rabi (Oct-Mar)", "water": "Low", "yield": "1-2 t/ha",
                 "fertilizer": "Low N, Rhizobium inoculation, P-rich fertilizer"},
    "kidneybeans": {"season": "Rabi/Kharif", "water": "Moderate", "yield": "1.5-2.5 t/ha",
                    "fertilizer": "Balanced NPK, low N"},
    "pigeonpeas": {"season": "Kharif (Jun-Dec)", "water": "Low-Moderate", "yield": "0.8-1.5 t/ha",
                   "fertilizer": "Low N, P-rich"},
    "mothbeans": {"season": "Kharif", "water": "Low (drought tolerant)", "yield": "0.4-0.8 t/ha",
                  "fertilizer": "Minimal N, P-rich"},
    "mungbean": {"season": "Kharif/Summer", "water": "Low-Moderate", "yield": "0.6-1 t/ha",
                 "fertilizer": "Low N, P & K balanced"},
    "blackgram": {"season": "Kharif/Rabi", "water": "Low-Moderate", "yield": "0.6-1 t/ha",
                  "fertilizer": "Low N, P-rich"},
    "lentil": {"season": "Rabi (Oct-Mar)", "water": "Low", "yield": "0.8-1.2 t/ha",
               "fertilizer": "Low N, balanced P & K"},
    "pomegranate": {"season": "Year-round (perennial)", "water": "Moderate", "yield": "10-15 t/ha",
                    "fertilizer": "Organic manure + NPK split doses"},
    "banana": {"season": "Year-round (perennial)", "water": "High", "yield": "30-40 t/ha",
               "fertilizer": "High N & K, moderate P"},
    "mango": {"season": "Year-round (perennial)", "water": "Moderate", "yield": "8-12 t/ha",
              "fertilizer": "FYM + balanced NPK"},
    "grapes": {"season": "Year-round (perennial)", "water": "Moderate", "yield": "15-20 t/ha",
               "fertilizer": "High P & K, moderate N"},
    "watermelon": {"season": "Summer", "water": "Moderate-High", "yield": "15-25 t/ha",
                   "fertilizer": "High N early, K during fruiting"},
    "muskmelon": {"season": "Summer", "water": "Moderate", "yield": "10-15 t/ha",
                  "fertilizer": "Balanced NPK"},
    "apple": {"season": "Temperate, perennial", "water": "Moderate", "yield": "10-20 t/ha",
              "fertilizer": "FYM + balanced NPK"},
    "orange": {"season": "Year-round (perennial)", "water": "Moderate", "yield": "10-15 t/ha",
               "fertilizer": "Balanced NPK + micronutrients"},
    "papaya": {"season": "Year-round (perennial)", "water": "Moderate-High", "yield": "30-50 t/ha",
               "fertilizer": "High N & K"},
    "coconut": {"season": "Year-round (perennial)", "water": "High", "yield": "8-10 t/ha (copra)",
                "fertilizer": "Organic manure + K-rich fertilizer"},
    "cotton": {"season": "Kharif (Apr-Oct)", "water": "Moderate", "yield": "1.5-2.5 t/ha",
               "fertilizer": "High N, balanced P & K"},
    "jute": {"season": "Kharif (Mar-Jul)", "water": "High", "yield": "2-3 t/ha (fiber)",
             "fertilizer": "Moderate N, P & K"},
    "coffee": {"season": "Year-round (perennial)", "water": "Moderate-High", "yield": "0.8-1.5 t/ha",
               "fertilizer": "Organic manure + balanced NPK"},
}


@st.cache_resource
def load_artifacts():
    with open(os.path.join(MODEL_DIR, "crop_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)
    return model, scaler, label_encoder


model, scaler, label_encoder = load_artifacts()

if "history" not in st.session_state:
    st.session_state.history = []


def predict_crop(values):
    X = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[0]
    classes = label_encoder.inverse_transform(np.arange(len(probs)))
    ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    top3 = [{"crop": c, "confidence": round(float(p) * 100, 2)} for c, p in ranked[:3]]
    return top3[0]["crop"], top3[0]["confidence"], top3


st.title("🌱 Smart Crop Recommendation System")
st.caption("Enter your soil nutrients and climate conditions to get the best crop recommendation.")

tab1, tab2, tab3 = st.tabs(["🔍 Predict", "📜 History (this session)", "ℹ️ Crop Info"])

with tab1:
    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            N = st.number_input("Nitrogen (N) kg/ha", min_value=0.0, max_value=200.0, value=90.0)
            temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=55.0, value=20.8)
        with col2:
            P = st.number_input("Phosphorus (P) kg/ha", min_value=0.0, max_value=200.0, value=42.0)
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0)
        with col3:
            K = st.number_input("Potassium (K) kg/ha", min_value=0.0, max_value=250.0, value=43.0)
            ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)

        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=202.0)
        submitted = st.form_submit_button("🌾 Recommend Crop", use_container_width=True)

    if submitted:
        values = [N, P, K, temperature, humidity, ph, rainfall]
        best_crop, confidence, top3 = predict_crop(values)
        info = CROP_INFO.get(best_crop, {})

        st.success(f"### Recommended Crop: **{best_crop.capitalize()}**")
        st.progress(int(confidence), text=f"Model confidence: {confidence}%")

        st.subheader("Top 3 Recommendations")
        cols = st.columns(3)
        for i, item in enumerate(top3):
            with cols[i]:
                st.metric(item["crop"].capitalize(), f"{item['confidence']}%")

        if info:
            st.subheader("Crop Details & Fertilizer Tips")
            st.write(f"**🌾 Season:** {info['season']}")
            st.write(f"**💧 Water Requirement:** {info['water']}")
            st.write(f"**📈 Expected Yield:** {info['yield']}")
            st.write(f"**🧪 Fertilizer Recommendation:** {info['fertilizer']}")

        st.session_state.history.insert(0, {
            "N": N, "P": P, "K": K, "temperature": temperature, "humidity": humidity,
            "ph": ph, "rainfall": rainfall, "predicted_crop": best_crop,
            "confidence": confidence, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

with tab2:
    st.subheader("Prediction History (current session only)")
    st.caption("Note: Streamlit Cloud resets this on app restart — for persistent history, use the Flask + SQLite version of this project.")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True)
        st.bar_chart(df["predicted_crop"].value_counts())
    else:
        st.info("No predictions yet. Go to the Predict tab to get started.")

with tab3:
    st.subheader("Browse Crop Information")
    crop_choice = st.selectbox("Select a crop", sorted(CROP_INFO.keys()))
    info = CROP_INFO[crop_choice]
    st.write(f"**🌾 Season:** {info['season']}")
    st.write(f"**💧 Water Requirement:** {info['water']}")
    st.write(f"**📈 Expected Yield:** {info['yield']}")
    st.write(f"**🧪 Fertilizer Recommendation:** {info['fertilizer']}")

st.divider()
st.caption("Built with Streamlit & Scikit-learn · Random Forest model (97.3% test accuracy)")
