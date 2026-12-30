
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

MODEL_PATH = "model/student_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found!")
    st.info("Please run: python train_model.py")
    st.stop()

model = load_model()

st.title("🎓 Student Performance Prediction")

st.write(
    "Machine Learning Based Student Academic "
    "Performance Classification System"
)

st.divider()

st.subheader("Enter Student Information")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.number_input(
        "Daily Study Hours",
        min_value=0.0,
        max_value=24.0,
        value=4.0,
        step=0.5
    )

    attendance = st.number_input(
        "Attendance Percentage",
        min_value=0,
        max_value=100,
        value=80
    )

    previous_marks = st.number_input(
        "Previous Marks",
        min_value=0,
        max_value=100,
        value=70
    )

with col2:
    assignment_score = st.number_input(
        "Assignment Score",
        min_value=0,
        max_value=100,
        value=75
    )

    sleep_hours = st.number_input(
        "Daily Sleep Hours",
        min_value=0.0,
        max_value=24.0,
        value=7.0,
        step=0.5
    )

    extracurricular = st.selectbox(
        "Extracurricular Activities",
        ["No", "Yes"]
    )

st.divider()

if st.button("Predict Student Performance"):

    input_data = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance": [attendance],
        "previous_marks": [previous_marks],
        "assignment_score": [assignment_score],
        "sleep_hours": [sleep_hours],
        "extracurricular": [extracurricular]
    })

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == "High":
        st.success(
            "High Performance: The student is "
            "predicted to perform well."
        )

    elif prediction == "Medium":
        st.warning(
            "Medium Performance: The student is "
            "predicted to have moderate performance."
        )

    else:
        st.error(
            "Low Performance: The student may need "
            "additional academic support."
        )

    probabilities = model.predict_proba(input_data)[0]

    probability_data = pd.DataFrame({
        "Performance": model.classes_,
        "Probability (%)": probabilities * 100
    })

    st.subheader("Prediction Confidence")

    st.bar_chart(
        probability_data.set_index("Performance")
    )

    st.dataframe(
        probability_data,
        hide_index=True,
        use_container_width=True
    )

st.divider()

st.caption(
    "Student Performance Prediction | "
    "Machine Learning Classification Project"
)
