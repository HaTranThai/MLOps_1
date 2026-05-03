import os
import streamlit as st
import requests
import pandas as pd

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

st.set_page_config(
    page_title="MLOps Basic UI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 MLOps Basic Prediction App")

st.markdown(
    """
    Ứng dụng này minh họa một pipeline MLOps cơ bản.

    Người dùng nhập dữ liệu trên giao diện Streamlit.
    Sau đó Streamlit gửi request đến FastAPI.
    FastAPI load model đã huấn luyện và trả về kết quả dự đoán.
    """
)

st.divider()

st.subheader("Nhập dữ liệu đầu vào")

feature_1 = st.number_input("Feature 1", min_value=0.0, max_value=10.0, value=5.1, step=0.1)
feature_2 = st.number_input("Feature 2", min_value=0.0, max_value=10.0, value=3.5, step=0.1)
feature_3 = st.number_input("Feature 3", min_value=0.0, max_value=10.0, value=1.4, step=0.1)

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
            prediction = result["prediction"]

            st.success(f"Kết quả dự đoán: {prediction}")

            if prediction == 0:
                st.info("Model dự đoán thuộc nhóm 0.")
            else:
                st.info("Model dự đoán thuộc nhóm 1.")
        else:
            st.error("API trả về lỗi.")
            st.write(response.text)

    except requests.exceptions.ConnectionError:
        st.error("Không kết nối được đến FastAPI.")