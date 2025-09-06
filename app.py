import streamlit as st
import pandas as pd
import numpy as np
import joblib

from transformers import binary_cleanup
# Load your model
model = joblib.load("attrition_model.joblib")

st.set_page_config(page_title="Attrition Prediction", layout="wide")

st.title("Attrition Prediction App")

st.markdown("""
This app predicts **Attrition** based on user-provided customer or employee details.
""")

# Build input form
st.header("Enter Details")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        Age = st.number_input("Age", min_value=18, max_value=100, value=30)
        TypeofContact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
        CityTier = st.selectbox("City Tier", [1, 2, 3])
        DurationOfPitch = st.number_input("Duration Of Pitch", min_value=0, value=10)
        Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        Gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"])
        OverTime=st.selectbox("OverTime",["Yes","No"])

    with col2:
        NumberOfFollowups = st.number_input("Number Of Followups", min_value=0, value=2)
        ProductPitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        PreferredPropertyStar = st.selectbox("Preferred Property Star", [1, 2, 3, 4, 5])
        MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
        NumberOfTrips = st.number_input("Number Of Trips", min_value=0, value=1)
        Passport = st.selectbox("Passport", [0, 1])

    with col3:
        PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", 1, 5, 3)
        OwnCar = st.selectbox("Own Car", [0, 1])
        Designation = st.selectbox("Designation", ["Executive", "Manager", "AVP", "VP", "Senior Manager"])
        MonthlyIncome = st.number_input("Monthly Income", min_value=0, value=50000)
        TotalVisiting = st.number_input("Total Visiting", min_value=0, value=5)

    submitted = st.form_submit_button("Predict")

    if submitted:
        # Create a single-row DataFrame
        input_data = pd.DataFrame({
            'Age': [Age],
            'TypeofContact': [TypeofContact],
            'CityTier': [CityTier],
            'DurationOfPitch': [DurationOfPitch],
            'Occupation': [Occupation],
            'Gender': [Gender],
            'NumberOfFollowups': [NumberOfFollowups],
            'ProductPitched': [ProductPitched],
            'PreferredPropertyStar': [PreferredPropertyStar],
            'MaritalStatus': [MaritalStatus],
            'NumberOfTrips': [NumberOfTrips],
            'Passport': [Passport],
            'PitchSatisfactionScore': [PitchSatisfactionScore],
            'OwnCar': [OwnCar],
            'Designation': [Designation],
            'MonthlyIncome': [MonthlyIncome],
            'TotalVisiting': [TotalVisiting]
        })

        # Predict
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]

        st.success(f"Prediction: **Attrition = {prediction}**")
        st.write(f"Probability of Attrition (1): {proba[1]:.2f}")
        st.write(f"Probability of No Attrition (0): {proba[0]:.2f}")