import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")

st.title("Telco Customer Churn Predictor")
st.write("Predict the probability that a telecom customer will churn. Built with LightGBM after full feature engineering and evaluation.")

@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.joblib")

model = load_model()

st.sidebar.header("Customer Profile")

gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
phone = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_sec = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
online_bak = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment = st.sidebar.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
monthly = st.sidebar.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0)
total = st.sidebar.number_input("Total Charges", min_value=0.0, value=tenure * monthly)

if st.sidebar.button("Predict Churn Risk"):
    input_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone],
        "MultipleLines": [multiple],
        "InternetService": [internet],
        "OnlineSecurity": [online_sec],
        "OnlineBackup": [online_bak],
        "DeviceProtection": [device],
        "TechSupport": [tech],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless],
        "PaymentMethod": [payment],
        "MonthlyCharges": [monthly],
        "TotalCharges": [total],
    })
    proba = model.predict_proba(input_data)[0, 1]
    st.metric("Churn Probability", f"{proba:.1%}")
    if proba > 0.5:
        st.warning("High risk of churn. Consider retention offer.")
    else:
        st.success("Lower risk of churn.")
    st.dataframe(input_data.T)
