
import streamlit as st
import joblib
import pandas as pd

# Load Machine Learning Pipeline
model = joblib.load('disaster_severity_pipeline.pkl')

st.title("Disaster Event Severity Prediction System")

st.write("Enter Disaster Details Below")

# User Inputs
disaster_type = st.selectbox(
    "Disaster Type",
    ["Flood", "Earthquake", "Cyclone", "Wildfire", "Drought"]
)

location = st.selectbox(
    "Location",
    ["India", "USA", "Japan", "China", "Australia"]
)

aid_provided = st.selectbox(
    "Aid Provided",
    ["Yes", "No"]
)

latitude = st.number_input("Latitude", value=20.0)
longitude = st.number_input("Longitude", value=78.0)
affected_population = st.number_input("Affected Population", value=10000)
estimated_economic_loss_usd = st.number_input(
    "Estimated Economic Loss (USD)", value=1000000
)
response_time_hours = st.number_input("Response Time (Hours)", value=24.0)
infrastructure_damage_index = st.number_input(
    "Infrastructure Damage Index", value=0.5
)
year = st.number_input("Year", value=2025)
month = st.number_input("Month", value=1)
day = st.number_input("Day", value=1)

# Prediction Button
if st.button("Predict"):

    input_data = pd.DataFrame([{
        "disaster_type": disaster_type,
        "location": location,
        "aid_provided": aid_provided,
        "latitude": latitude,
        "longitude": longitude,
        "affected_population": affected_population,
        "estimated_economic_loss_usd": estimated_economic_loss_usd,
        "response_time_hours": response_time_hours,
        "infrastructure_damage_index": infrastructure_damage_index,
        "year": year,
        "month": month,
        "day": day
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.error("Prediction: Major Disaster")
    else:
        st.success("Prediction: Non-Major Disaster")

    st.metric(
        "Prediction Confidence",
        f"{max(probability) * 100:.2f}%"
    )
