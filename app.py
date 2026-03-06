import streamlit as st
import joblib
import pandas as pd
import numpy as np
from agents import run_all_agents
from dotenv import load_dotenv

load_dotenv()

# ─── LOAD MODEL ───
model = joblib.load('risk_model.pkl')
le_purpose = joblib.load('le_purpose.pkl')
le_marital = joblib.load('le_marital.pkl')
le_risk = joblib.load('le_risk.pkl')
features = joblib.load('model_features.pkl')

# ─── PAGE CONFIG ───
st.set_page_config(
    page_title="AI Financial Risk Analyser",
    page_icon="💰",
    layout="wide"
)

# ─── HEADER ───
st.title("💰 AI Financial Risk Analyser")
st.markdown("Enter customer financial details to get an AI-powered risk assessment.")
st.divider()

# ─── INPUT FORM ───
st.subheader("📋 Customer Financial Profile")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 18, 80, 35)
    income = st.number_input("Annual Income ($)", 10000, 500000, 60000, step=1000)
    loan_amount = st.number_input("Loan Amount ($)", 1000, 1000000, 150000, step=1000)
    employment_years = st.number_input("Years Employed", 0, 50, 5)

with col2:
    credit_score = st.slider("Credit Score", 300, 850, 650)
    existing_debt = st.number_input("Existing Debt ($)", 0, 500000, 10000, step=500)
    num_credit_cards = st.number_input("Number of Credit Cards", 0, 20, 2)
    missed_payments = st.number_input("Missed Payments (last 2 years)", 0, 20, 0)

with col3:
    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["home", "car", "education", "business", "personal"]
    )
    marital_status = st.selectbox(
        "Marital Status",
        ["single", "married", "divorced"]
    )

    # Derived metrics
    debt_to_income = (existing_debt / income * 100) if income > 0 else 0
    loan_to_income = (loan_amount / income) if income > 0 else 0

    st.metric("Debt-to-Income Ratio", f"{debt_to_income:.1f}%")
    st.metric("Loan-to-Income Ratio", f"{loan_to_income:.1f}x")

st.divider()

# ─── ANALYSE BUTTON ───
if st.button("🔍 Analyse Risk", use_container_width=True):

    # Prepare input for ML model
    purpose_encoded = le_purpose.transform([loan_purpose])[0]
    marital_encoded = le_marital.transform([marital_status])[0]

    input_data = pd.DataFrame([[
        age, income, loan_amount, credit_score,
        employment_years, existing_debt, num_credit_cards,
        missed_payments, purpose_encoded, marital_encoded
    ]], columns=features)

    # ML Prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    risk_level = le_risk.inverse_transform([prediction])[0]
    risk_probability = round(max(probability) * 100, 1)

    # ─── RISK DISPLAY ───
    st.subheader("🎯 ML Risk Assessment")

    col1, col2, col3 = st.columns(3)

    with col1:
        if risk_level == "High":
            st.error(f"⚠️ Risk Level: {risk_level}")
        elif risk_level == "Medium":
            st.warning(f"⚡ Risk Level: {risk_level}")
        else:
            st.success(f"✅ Risk Level: {risk_level}")

    with col2:
        st.metric("Risk Probability", f"{risk_probability}%")

    with col3:
        st.metric("Credit Score Rating",
            "Poor" if credit_score < 580 else
            "Fair" if credit_score < 670 else
            "Good" if credit_score < 740 else "Excellent"
        )

    st.divider()

    # ─── AI AGENTS ───
    st.subheader("🤖 AI Agent Analysis")

    profile = {
        "age": age,
        "income": income,
        "loan_amount": loan_amount,
        "credit_score": credit_score,
        "employment_years": employment_years,
        "existing_debt": existing_debt,
        "num_credit_cards": num_credit_cards,
        "missed_payments": missed_payments,
        "loan_purpose": loan_purpose,
        "marital_status": marital_status,
        "risk_level": risk_level,
        "risk_probability": risk_probability
    }

    with st.spinner("🧠 Running AI agents — please wait..."):
        results = run_all_agents(profile)

    # Display agent results
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Risk Analysis")
        st.info(results["analysis"])

    with col2:
        st.markdown("### 💡 Recommendations")
        st.success(results["recommendations"])

    st.markdown("### 📋 Executive Summary")
    st.warning(results["executive_summary"])

    st.divider()

    # ─── DOWNLOAD REPORT ───
    report = f"""
AI FINANCIAL RISK ASSESSMENT REPORT
{'='*50}

CUSTOMER PROFILE
{'='*50}
Age: {age}
Annual Income: ${income:,}
Loan Amount: ${loan_amount:,}
Credit Score: {credit_score}
Employment Years: {employment_years}
Existing Debt: ${existing_debt:,}
Missed Payments: {missed_payments}
Loan Purpose: {loan_purpose}
Marital Status: {marital_status}

RISK ASSESSMENT
{'='*50}
Risk Level: {risk_level}
Risk Probability: {risk_probability}%
Debt-to-Income Ratio: {debt_to_income:.1f}%
Loan-to-Income Ratio: {loan_to_income:.1f}x

AI RISK ANALYSIS
{'='*50}
{results['analysis']}

RECOMMENDATIONS
{'='*50}
{results['recommendations']}

EXECUTIVE SUMMARY
{'='*50}
{results['executive_summary']}
"""

    st.download_button(
        label="📥 Download Full Report",
        data=report,
        file_name="financial_risk_report.txt",
        mime="text/plain",
        use_container_width=True
    )

    st.success("✅ Analysis Complete!")