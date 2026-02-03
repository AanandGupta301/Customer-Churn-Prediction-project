import streamlit as st
import pickle
import pandas as pd

# DIRECT MODEL LOAD
model = pickle.load(open("customer_churn_model.pkl", "rb"))

st.title("Customer Churn Prediction")

# ✅ Input limits added
tenure = st.number_input(
    "Tenure (months)",
    min_value=0,
    max_value=72
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=20.0,
    max_value=120.0
)

if st.button("Predict"):
    X = pd.DataFrame(
        [[tenure, monthly]],
        columns=["tenure", "MonthlyCharges"]
    )

    # Prediction
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]   # churn probability

    if pred == 1:
        st.error("Customer will CHURN")
    else:
        st.success("Customer will NOT churn")

    # Probability show
    st.info(f"Churn probability: {prob*100:.1f}%")
