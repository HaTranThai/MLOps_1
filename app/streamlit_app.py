import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

st.set_page_config(
    page_title="Classification MLOps Demo",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Classification Prediction App")

st.write(
    """
    Demo hệ thống MLOps cơ bản:
    MLflow Tracking + Model Registry + FastAPI + Streamlit.
    """
)

st.info("FastAPI sẽ load model từ MLflow Model Registry với alias `champion`.")

st.divider()

st.subheader("Nhập dữ liệu đầu vào")

feature_1 = st.number_input("Feature 1", value=5.1, step=0.1)
feature_2 = st.number_input("Feature 2", value=3.5, step=0.1)
feature_3 = st.number_input("Feature 3", value=1.4, step=0.1)

input_data = {
    "feature_1": feature_1,
    "feature_2": feature_2,
    "feature_3": feature_3
}

st.subheader("Dữ liệu gửi đến API")
st.dataframe(pd.DataFrame([input_data]))

if st.button("Dự đoán"):
    try:
        response = requests.post(API_URL, json=input_data)

        if response.status_code == 200:
            result = response.json()

            st.success(f"Kết quả dự đoán: {result['prediction']}")

            if "model_uri" in result:
                st.caption(f"Model URI: {result['model_uri']}")
        else:
            st.error("API trả về lỗi.")
            st.code(response.text)

    except requests.exceptions.ConnectionError:
        st.error("Không kết nối được đến FastAPI. Hãy chạy API trước.")