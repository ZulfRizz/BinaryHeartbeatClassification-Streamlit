# --- SIMPAN KODE INI SEBAGAI app.py ---
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.io import arff
import matplotlib.pyplot as plt
import joblib  # Library untuk memuat scaler

# Judul Aplikasi
st.title("Aplikasi Deteksi Kelainan Detak Jantung")
st.write("Aplikasi ini menggunakan Deep Learning (CNN) untuk mendeteksi anomali sinyal jantung.")

# 1. Load Model & Scaler


@st.cache_resource
def load_resources():
    try:
        model = tf.keras.models.load_model('heartbeat_cnn_model.h5')
        # Load scaler yang disimpan dari notebook
        scaler = joblib.load('scaler.save')
        return model, scaler
    except Exception as e:
        st.error(f"Gagal memuat resource: {e}")
        return None, None


model, scaler = load_resources()

if model is not None and scaler is not None:
    st.success("Model dan Scaler berhasil dimuat!")

    # 2. File Uploader
    uploaded_file = st.file_uploader(
        "Upload file sinyal (.arff atau .csv)", type=['arff', 'csv'])

    if uploaded_file is not None:
        try:
            # Baca File
            if uploaded_file.name.endswith('.arff'):
                with open("temp_upload.arff", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                data, meta = arff.loadarff("temp_upload.arff")
                df = pd.DataFrame(data)
                signal_data = df.iloc[:, :-1].values
            elif uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
                signal_data = df.iloc[:, :-1].values

            # Pilih Sampel
            sample_index = st.slider(
                "Pilih indeks sampel:", 0, len(signal_data)-1, 0)
            current_signal_raw = signal_data[sample_index]

            # 3. PREPROCESSING (Sangat Penting!)
            # Kita harus men-standarisasi sinyal input menggunakan scaler yang sama dengan training
            # Scaler butuh input 2D (samples, features)
            current_signal_scaled = scaler.transform(
                current_signal_raw.reshape(1, -1))

            # Reshape ke 3D untuk model CNN (1, 18530, 1)
            input_signal = current_signal_scaled.reshape(1, 18530, 1)

            # Visualisasi
            st.subheader("Visualisasi Sinyal")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(current_signal_raw, label='Original Signal')
            ax.set_title(f"Sinyal Detak Jantung (Sampel {sample_index})")
            st.pyplot(fig)

            # 4. PREDIKSI
            if st.button("Prediksi"):
                prediction_prob = model.predict(input_signal)[0][0]

                # --- PERBAIKAN LOGIKA LABEL ---
                # LabelEncoder: Abnormal=0, Normal=1
                # Output Model (Sigmoid): Probabilitas menuju ke kelas 1 (Normal)

                # Jika probabilitas < 0.5 artinya model yakin ini KELAS 0 (Abnormal)
                # Jika probabilitas > 0.5 artinya model yakin ini KELAS 1 (Normal)

                if prediction_prob < 0.5:
                    prediction_class = "Abnormal"
                    confidence = 1 - prediction_prob  # Confidence menuju 0
                    st.error(f"Hasil: **{prediction_class}**")
                else:
                    prediction_class = "Normal"
                    confidence = prediction_prob  # Confidence menuju 1
                    st.success(f"Hasil: **{prediction_class}**")

                st.write(
                    f"Probabilitas Model (arah ke Normal): {prediction_prob:.4f}")
                st.write(f"Tingkat Keyakinan: {confidence*100:.2f}%")

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")
