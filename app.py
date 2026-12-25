import streamlit as st
import joblib
import pandas as pd

# Load Model
model = joblib.load("models/fake_job_model.pkl")

# Page Configuration
st.set_page_config(
    page_title="Fake Job Detection",
    page_icon="🔍"
)

st.title("AI-Based Fake Job Posting Detection System")

st.write("Enter Job Details to Detect Fake or Genuine Jobs")

# Input Fields
title = st.text_input("Job Title")

location = st.text_input("Job Location")

company_profile = st.text_area("Company Profile")

description = st.text_area("Job Description")

requirements = st.text_area("Job Requirements")

benefits = st.text_area("Job Benefits")

employment_type = st.selectbox(
    "Employment Type",
    ["Full-time", "Part-time", "Contract", "Temporary"]
)

# Prediction
if st.button("Detect Fake Job"):

    if not any([
        title, location, company_profile,
        description, requirements, benefits
    ]):
        st.warning("Please enter job details.")

    else:

        text = " ".join([
            title,
            location,
            company_profile,
            description,
            requirements,
            benefits,
            employment_type
        ])

        prediction = model.predict(pd.Series([text]))[0]

        probabilities = model.predict_proba(
            pd.Series([text])
        )[0]

        fake_probability = probabilities[
            list(model.classes_).index(1)
        ]

        if prediction == 1:

            st.error("⚠️ FAKE JOB POSTING DETECTED!")

        else:

            st.success("✅ GENUINE JOB POSTING")

        st.metric(
            "Fake Job Probability",
            f"{fake_probability * 100:.2f}%"
        )

        st.info(
            "This is an ML prediction. "
            "Always verify the company independently."
        )