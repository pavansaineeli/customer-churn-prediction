"""Streamlit app: enter customer details, get churn probability."""
import joblib
import pandas as pd
import streamlit as st

from train import load_data


@st.cache_resource
def load():
    import os
    from train import main
    if not os.path.exists("model.joblib"):
        main()    # train the model if it isn't there
    return joblib.load("model.joblib"), load_data()[0]
model, X = load()
st.title("Customer Churn Predictor")
st.caption("Defaults are typical values. Change them to match a customer.")

row = {}
for col in X.columns:
    if col == "TotalCharges":
        continue
    if col == "tenure":
        row[col] = st.slider("Tenure (months)", 0, 72, 12)
    elif col == "MonthlyCharges":
        row[col] = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
    elif col == "SeniorCitizen":
        row[col] = int(st.checkbox("Senior citizen"))
    else:
        row[col] = st.selectbox(col, sorted(X[col].unique()))
# Approximation, so the two charge fields stay consistent
row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]

if st.button("Predict"):
    p = model.predict_proba(pd.DataFrame([row])[X.columns])[0, 1]
    st.metric("Churn risk score", f"{p:.0%}")
    st.write("Likely to leave" if p >= 0.5 else "Likely to stay")
