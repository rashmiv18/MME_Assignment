import streamlit as st
import pandas as pd
import joblib
import os

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(page_title="MMM Dashboard", layout="wide")
st.title("📊 Marketing Mix Modeling (MMM) with Mediation")

# ---------------------------
# Paths
# ---------------------------
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "../data/weekly_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "../outputs/revenue_model.pkl")

# ---------------------------
# Load Data
# ---------------------------
st.text("Loading dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=['week'])
st.write("### Sample Weekly Data")
st.dataframe(df.head())
st.write("Columns in DataFrame:", df.columns.tolist())

# ---------------------------
# Load Trained Model
# ---------------------------
st.text("Loading model...")
model_rev = joblib.load(MODEL_PATH)

# ---------------------------
# Sidebar Inputs
# ---------------------------
st.sidebar.header("Adjust Marketing Inputs")

facebook = st.sidebar.number_input(
    "Facebook Spend", float(df['Facebook_spend'].min()), float(df['Facebook_spend'].max()), float(df['Facebook_spend'].min())
)
tiktok = st.sidebar.number_input(
    "TikTok Spend", float(df['tiktok_spend'].min()), float(df['tiktok_spend'].max()), float(df['tiktok_spend'].min())
)
snapchat = st.sidebar.number_input(
    "Snapchat Spend", float(df['snapchat_spend'].min()), float(df['snapchat_spend'].max()), float(df['snapchat_spend'].min())
)
email = st.sidebar.number_input(
    "Email Volume", float(df['email_count'].min()), float(df['email_count'].max()), float(df['email_count'].min())
)
sms = st.sidebar.number_input(
    "SMS Volume", float(df['sms_count'].min()), float(df['sms_count'].max()), float(df['sms_count'].min())
)
price = st.sidebar.number_input(
    "Average Price", float(df['avg_price'].min()), float(df['avg_price'].max()), float(df['avg_price'].min())
)
promotions = st.sidebar.number_input(
    "Promotions", float(df['promotion_flag'].min()), float(df['promotion_flag'].max()), float(df['promotion_flag'].min())
)

# ---------------------------
# Mediation Logic: Social -> Google
# ---------------------------
google_pred = 0.5*facebook + 0.3*tiktok + 0.2*snapchat  # simple proxy

import numpy as np
X_input = pd.DataFrame({
    'google_pred_log': [np.log(google_pred + 1)],
    'email_log': [np.log(email + 1)],
    'sms_log': [np.log(sms + 1)],
    'price_log': [np.log(price + 1)],
    'promotions_log': [np.log(promotions + 1)]
})

# ---------------------------
# Predict Revenue
# ---------------------------
predicted_revenue = model_rev.predict(X_input)[0]

st.write("### Predicted Revenue")
st.metric(label="Revenue Forecast", value=f"${predicted_revenue:,.2f}")

# ---------------------------
# Interactive Charts
# ---------------------------
st.subheader("Revenue Trend Over Time")
st.line_chart(df.set_index('week')['revenue'])

st.subheader("Marketing Spend Trends")
st.line_chart(df.set_index('week')[['Facebook_spend', 'tiktok_spend', 'snapchat_spend', 'google_spend']])

st.subheader("Promotions and Email/SMS Impact")
st.line_chart(df.set_index('week')[['promotion_flag', 'email_count', 'sms_count']])
