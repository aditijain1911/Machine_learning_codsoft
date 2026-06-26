import streamlit as st
import pandas as pd
import numpy as np
import pickle


model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
train_columns = pickle.load(open("columns.pkl", "rb"))


st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.markdown("Enter transaction details to check if it is **Fraud or Genuine**")


st.sidebar.header("Transaction Input")

amt = st.sidebar.number_input("Transaction Amount", 0.0)
lat = st.sidebar.number_input("Latitude")
long = st.sidebar.number_input("Longitude")
city_pop = st.sidebar.number_input("City Population", 0)
merch_lat = st.sidebar.number_input("Merchant Latitude")
merch_long = st.sidebar.number_input("Merchant Longitude")
unix_time = st.sidebar.number_input("Unix Time", 0)

if st.sidebar.button("Predict Fraud "):

    
    input_dict = {
        "amt": amt,
        "lat": lat,
        "long": long,
        "city_pop": city_pop,
        "merch_lat": merch_lat,
        "merch_long": merch_long,
        "unix_time": unix_time
    }

    input_df = pd.DataFrame([input_dict])

    # Align with training columns
    input_df = input_df.reindex(columns=train_columns, fill_value=0)

    # Scale
    input_scaled = scaler.transform(input_df)

    
    prediction = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)

   
    st.subheader("Result")

    if prediction[0] == 1:
        st.error(" FRAUD TRANSACTION DETECTED")
    else:
        st.success(" GENUINE TRANSACTION")

    st.write("### Probability Scores")
    st.write(f"Genuine Probability: {prob[0][0]:.2f}")
    st.write(f"Fraud Probability: {prob[0][1]:.2f}")

    # Progress bar for fraud probability
    st.progress(float(prob[0][1]))