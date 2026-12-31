
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("Student Performance Prediction")

st.write("Enter Student Details to Predict Academic Performance")

st.divider()

MODEL_PATH = "model/student_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Please train the model first.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.subheader("Enter Student Details")

study_hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=6.0,
    step=0.5
)

attendance = st.number_input(
    "Attendance (%)",
    min_value=0,
    max_value=100,
    value=85
)

previous_marks = st.number_input(
    "Previous Marks",
    min_value=0,
    max_value=100,
    value=75
)

assignment_score = st.number_input(
    "Assignment Score",
    min_value=0,
    max_value=100,
    value=80
)

sleep_hours = st.number_input(
    "Sleep Hours",
    min_value=0.0,
    max_value=24.0,
    value=7.0,
    step=0.5
)

extracurricular = st.selectbox(
    "Extracurricular Activities",
    ["Yes", "No"]
)

st.divider()

if st.button("Predict Student Performance", type="primary"):

    input_data = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance": [attendance],
        "previous_marks": [previous_marks],
        "assignment_score": [assignment_score],
        "sleep_hours": [sleep_hours],
        "extracurricular": [extracurricular]
    })

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed Successfully!")

    st.subheader("Predicted Student Performance")

    st.metric(
        label="Performance Category",
        value=prediction
    )

    st.info(
        "This prediction is generated using a Machine Learning model "
        "for educational purposes."
    )
