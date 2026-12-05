
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict the survival result.")

# Load trained model
@st.cache_resource
def load_model():
    model_path = Path("model.joblib")
    if not model_path.exists():
        raise FileNotFoundError("model.joblib not found.")

    model = joblib.load(model_path)
    return model

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

st.subheader("Passenger Details")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

age = st.slider(
    "Age",
    min_value=1,
    max_value=80,
    value=25
)

fare = st.number_input(
    "Ticket Fare",
    min_value=0.0,
    max_value=600.0,
    value=32.0,
    step=1.0
)

if st.button("Predict Survival", type="primary"):
    # Same encoding and feature order used during model training
    sex_encoded = 1 if gender == "Female" else 0

    input_data = pd.DataFrame([{
        "pclass": pclass,
        "sex": sex_encoded,
        "age": age,
        "fare": fare
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if int(prediction) == 1:
            st.success("The model predicts that the passenger would survive.")
        else:
            st.error("The model predicts that the passenger would not survive.")

        st.caption(
            "This is an educational prediction based on a historical dataset, "
            "not a guarantee of an actual outcome."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption("Built using Python, Streamlit and Scikit-Learn.")
