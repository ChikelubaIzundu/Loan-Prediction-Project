
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Loan Prediction System",
    page_icon="🏦",
    layout="centered"
)

# Load trained model and scaler
model = joblib.load("loan_prediction_model.pkl")
scaler = joblib.load("loan_scaler.pkl")

# Features in the exact order used during model training
features = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area"
]

# Application interface
st.title("LOAN PREDICTION SYSTEM")
st.write("Hello, Enter the applicant's information below.")

# Collect user information
gender = st.selectbox("Gender", ["Male", "Female"])

married = st.selectbox("Married", ["Yes", "No"])

dependents = st.selectbox(
    "Number of Dependents",
    ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["Yes", "No"]
)

applicant_income = st.number_input(
    "Applicant Income", min_value=0.0
)

coapplicant_income = st.number_input(
    "Coapplicant Income", min_value=0.0
)

loan_amount = st.number_input(
    "Loan Amount", min_value=0.0
)

loan_term = st.number_input(
    "Loan Amount Term (months)", min_value=1
)

credit_history = st.selectbox(
    "Credit History",
    [1.0, 0.0],
    format_func=lambda x: "Good" if x == 1.0 else "Poor"
)

property_area = st.selectbox(
    "Property Area",
    ["Urban", "Rural", "Semiurban"]
)

# Convert inputs to match notebook encoding
input_data = pd.DataFrame([{
    "Gender": 1 if gender == "Male" else 0,
    "Married": 1 if married == "Yes" else 0,
    "Dependents": 4 if dependents == "3+" else int(dependents),
    "Education": 1 if education == "Graduate" else 0,
    "Self_Employed": 1 if self_employed == "Yes" else 0,
    "ApplicantIncome": applicant_income,
    "CoapplicantIncome": coapplicant_income,
    "LoanAmount": loan_amount,
    "Loan_Amount_Term": loan_term,
    "Credit_History": credit_history,
    "Property_Area": {
        "Rural": 0,
        "Semiurban": 1,
        "Urban": 2
    }[property_area]
}])

# Arrange columns in training order
input_data = input_data[features]

# Make prediction
if st.button("Predict Loan Status"):

    try:
        scaled_data = scaler.transform(input_data)

        prediction = model.predict(scaled_data)

        if prediction[0] == 1:
            st.success("Congratulations! Loan Approved.")
        else:
            st.error("Loan Not Approved.")

    except Exception as e:
        st.error(f"Prediction error: {e}")
