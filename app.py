import streamlit as st
import pandas as pd
import pickle
import numpy as np
from pathlib import Path

# 1. Page Config & Title
st.set_page_config(page_title="Hotel Reservation Cancellation Predictor", layout="centered")
st.title("🏨 Hotel Reservation Cancellation Predictor")
st.write("""
This application helps revenue managers predict the probability that a booked reservation will be canceled,
allowing for optimized, data-driven overbooking decisions.
""")

# 2. Load the pre-trained Decision Tree model
@st.cache_resource
def load_model():
    try:
        # Look for model.pkl in the same directory as this script
        model_file = Path(__file__).parent / "model.pkl"
    except NameError:
        model_file = Path.cwd() / "model.pkl"
        
    try:
        with open(model_file, "rb") as file:
            return pickle.load(file)
    except FileNotFoundError:
        st.error("⚠️ Error: 'model.pkl' not found. Please upload it to your GitHub root folder alongside this app.py file.")
        return None

model = load_model()

if model is not None:
    st.subheader("Enter Reservation Details")

    # 3. Collect User Inputs
    lead_time = st.number_input("Lead Time (Days since booking was made)", min_value=0, max_value=740, value=30, step=1)
    origin_portugal = st.selectbox("Is the guest's country of origin Portugal?", ["No", "Yes"])
    required_car_parking_spaces = st.number_input("Required Car Parking Spaces", min_value=0, max_value=10, value=0, step=1)
    total_of_special_requests = st.slider("Total Special Requests (e.g. high floor, twin bed)", min_value=0, max_value=5, value=0, step=1)

    market_segment = st.selectbox("Market Segment", ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Undefined"])
    deposit_type = st.selectbox("Deposit Type", ["No Deposit", "Non Refund", "Refundable"])

    # 4. Process Inputs to match the 13 training features exactly
    input_data = pd.DataFrame({
        'lead_time': [lead_time],
        'origin_portugal': [1 if origin_portugal == "Yes" else 0],
        'required_car_parking_spaces': [required_car_parking_spaces],
        'total_of_special_requests': [total_of_special_requests],
        'market_segment_Complementary': [1 if market_segment == "Complementary" else 0],
        'market_segment_Corporate': [1 if market_segment == "Corporate" else 0],
        'market_segment_Direct': [1 if market_segment == "Direct" else 0],
        'market_segment_Groups': [1 if market_segment == "Groups" else 0],
        'market_segment_Offline TA/TO': [1 if market_segment == "Offline TA/TO" else 0],
        'market_segment_Online TA': [1 if market_segment == "Online TA" else 0],
        'market_segment_Undefined': [1 if market_segment == "Undefined" else 0],
        'deposit_type_Non Refund': [1 if deposit_type == "Non Refund" else 0],
        'deposit_type_Refundable': [1 if deposit_type == "Refundable" else 0]
    })

    # 5. Run Prediction on Button Click
    if st.button("🔮 Predict Cancellation Probability"):
        # Extract probability of cancellation (class 1)
        prob = model.predict_proba(input_data)[0, 1]

        st.write("--- ")
        st.metric(label="Cancellation Probability", value=f"{prob:.1%}")

        # Optimal business decision threshold from Decision Tree analysis is 0.34
        threshold = 0.34
        if prob >= threshold:
            st.warning(f"🚨 **Decision Recommendation: OVERBOOK ROOM** (Probability is above the optimized threshold of {threshold:.0%})")
        else:
            st.success(f"✅ **Decision Recommendation: KEEP RESERVATION** (Low risk of cancellation)")
