import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

st.title("Finance Fraud & Anomaly Detection Dashboard")

# Load dataset
data = pd.read_csv("data/transactions.csv")

st.subheader("Transaction Dataset")
st.dataframe(data)

st.divider()

# Select features for ML
features = data[["Amount", "AccountAgeDays", "IsInternational"]]

# Train Isolation Forest model
model = IsolationForest(contamination=0.1, random_state=42)
data["Anomaly"] = model.fit_predict(features)

# Convert anomaly result to label
data["FraudLabel"] = data["Anomaly"].apply(lambda x: "Suspicious" if x == -1 else "Normal")

st.subheader("Fraud Detection Results")
st.dataframe(data)

st.divider()

# Metrics
fraud_count = data[data["FraudLabel"] == "Suspicious"].shape[0]
total_transactions = data.shape[0]

st.metric("Total Transactions", total_transactions)
st.metric("Suspicious Transactions Detected", fraud_count)

st.divider()

# Scatter plot
st.subheader("Anomaly Visualization (Amount vs Account Age)")
colors = data["FraudLabel"].map({"Normal": "blue", "Suspicious": "red"})

fig, ax = plt.subplots()
ax.scatter(data["AccountAgeDays"], data["Amount"], c=colors)
ax.set_xlabel("Account Age (Days)")
ax.set_ylabel("Transaction Amount")
ax.set_title("Fraud & Normal Transactions")
st.pyplot(fig)

st.divider()

# -------- AI Risk Insights --------

st.subheader("AI Risk Insights & Explanations")

def generate_risk_reason(row):
    reasons = []
    if row["Amount"] > 100000:
        reasons.append("High transaction amount")
    if row["AccountAgeDays"] < 5:
        reasons.append("Very new account")
    if row["IsInternational"] == 1:
        reasons.append("International transaction")
    if len(reasons) == 0:
        return "Normal transaction pattern"
    return ", ".join(reasons)

data["RiskReason"] = data.apply(generate_risk_reason, axis=1)

suspicious_data = data[data["FraudLabel"] == "Suspicious"]

st.subheader("Suspicious Transactions with Risk Reasons")
st.dataframe(suspicious_data[["TransactionID", "Amount", "AccountAgeDays", "IsInternational", "RiskReason"]])

st.divider()

st.write("AI Risk analysis completed successfully.")
