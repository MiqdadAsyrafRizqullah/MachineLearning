import streamlit as st
import pandas as pd
import joblib
import numpy as np
from xgboost import XGBRegressor

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Diamond Price Predictor",
    page_icon="💎",
    layout="wide"
)

# --- LOAD MODEL & COLUMNS ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('xgboost_diamonds_model.pkl')
        model_columns = joblib.load('model_columns.pkl')
        return model, model_columns
    except Exception as e:
        st.error(f"Error loading model assets: {e}")
        return None, None

model, model_columns = load_assets()

# --- HEADER ---
st.title("💎 Diamond Price Prediction (XGBoost)")
st.markdown("""
Aplikasi ini memprediksi harga berlian menggunakan model **XGBoost**. Berdasarkan evaluasi model pada file `miqdad_tugas_2_machine_learning.py`, 
model ini menunjukkan akurasi tertinggi dengan **R-Squared hingga 0.9816**.
""")

# --- SIDEBAR INPUT ---
st.sidebar.header("Karakteristik Berlian")

def get_user_input():
    # Fitur Numerik
    carat = st.sidebar.number_input("Carat (Berat)", min_value=0.1, max_value=5.0, value=0.23, step=0.01)
    depth = st.sidebar.number_input("Total Depth Percentage (%)", min_value=40.0, max_value=80.0, value=61.5, step=0.1)
    table = st.sidebar.number_input("Table width percentage (%)", min_value=40.0, max_value=90.0, value=55.0, step=0.1)
    x = st.sidebar.number_input("Length (x) mm", min_value=0.1, max_value=15.0, value=3.95, step=0.1)
    y = st.sidebar.number_input("Width (y) mm", min_value=0.1, max_value=15.0, value=3.98, step=0.1)
    z = st.sidebar.number_input("Depth (z) mm", min_value=0.1, max_value=10.0, value=2.43, step=0.1)
    
    # Fitur Kategorikal (Sesuai dataset diamonds)
    cut = st.sidebar.selectbox("Kualitas Potongan (Cut)", ['Ideal', 'Premium', 'Very Good', 'Good', 'Fair'])
    color = st.sidebar.selectbox("Warna (Color)", ['D', 'E', 'F', 'G', 'H', 'I', 'J'])
    clarity = st.sidebar.selectbox("Kejernihan (Clarity)", ['IF', 'VVS1', 'VVS2', 'VS1', 'VS2', 'SI1', 'SI2', 'I1'])
    
    raw_data = {
        'carat': carat, 'depth': depth, 'table': table,
        'x': x, 'y': y, 'z': z,
        'cut': cut, 'color': color, 'clarity': clarity
    }
    
    # --- PROSES INPUT UNTUK MODEL ---
    # 1. Buat DataFrame kosong dengan semua kolom yang diharapkan model
    input_df = pd.DataFrame(np.zeros((1, len(model_columns))), columns=model_columns)
    
    # 2. Isi nilai numerik
    for col in ['carat', 'depth', 'table', 'x', 'y', 'z']:
        if col in model_columns:
            input_df.loc[0, col] = raw_data[col]
            
    # 3. Isi nilai kategori (One-Hot Encoding matching)
    # Model dilatih dengan pd.get_dummies(..., drop_first=True)
    # Jadi kolomnya bernama: cut_Good, cut_Ideal, color_E, clarity_SI1, dll.
    for cat_name, cat_val in [('cut', cut), ('color', color), ('clarity', clarity)]:
        feature_name = f"{cat_name}_{cat_val}"
        if feature_name in model_columns:
            input_df.loc[0, feature_name] = 1
            
    return input_df.astype(float), raw_data

input_df, raw_data = get_user_input()

# --- BAGIAN UTAMA ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Ringkasan Input")
    st.write(pd.DataFrame(raw_data, index=["Nilai"]).T)

with col2:
    st.subheader("💰 Hasil Prediksi")
    if st.button("Hitung Harga Sekarang"):
        if model:
            # Lakukan prediksi
            prediction = model.predict(input_df)
            
            # Tampilkan hasil
            st.success(f"### Estimasi Harga: `${prediction[0]:,.2f}`")
            st.metric("Harga Prediksi", f"${prediction[0]:,.2f}")
            st.info("Prediksi ini menggunakan model XGBoost dengan performa terbaik.")
        else:
            st.error("Model atau metadata kolom tidak ditemukan.")

# --- FOOTER ---
st.markdown("---")
st.caption("Aplikasi Prediksi Berlian • XGBoost Model Implementation • Fixed Prediksi Logic")
