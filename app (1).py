import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# Load Saved Best Model Pipeline
# -------------------------------
with open("insurance_model.pkl", "rb") as f:
    model = pickle.load(f)

# -------------------------------
# Streamlit Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Insurance Claim Prediction",
    page_icon="💰",
    layout="centered"
)

st.title("🏥 Insurance Claim Prediction App")
st.write("Enter customer details below to predict the medical claim amount.")

st.markdown("---")

# -------------------------------
# User Input Section (Sidebar)
# -------------------------------

st.sidebar.header("Customer Information")

age = st.sidebar.number_input("Age", min_value=18, max_value=80, value=30)
bmi = st.sidebar.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
bloodpressure = st.sidebar.number_input("Blood Pressure", min_value=60, max_value=200, value=90)
children = st.sidebar.number_input("Number of Children", min_value=0, max_value=10, value=0)

gender = st.sidebar.selectbox("Gender", ["male", "female"])
diabetic = st.sidebar.selectbox("Diabetic", ["Yes", "No"])
smoker = st.sidebar.selectbox("Smoker", ["Yes", "No"])
region = st.sidebar.selectbox("Region", ["northwest", "northeast", "southeast", "southwest"])

# Add a little explanatory text on main page
st.markdown("""
### Instructions
Fill out the information in the sidebar and click **Predict Claim Amount** below.
The model will estimate the medical claim based on the provided features.
""")

st.markdown("---")

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("Predict Claim Amount"):

    # normalize categorical inputs to match training data
    # training set used capitalized "Yes"/"No" for diabetic and smoker
    diabetic_val = "Yes" if diabetic.lower() == "yes" else "No"
    smoker_val = "Yes" if smoker.lower() == "yes" else "No"

    # Create dataframe in same structure as training data
    input_data = pd.DataFrame({
        'age': [age],
        'bmi': [bmi],
        'bloodpressure': [bloodpressure],
        'children': [children],
        'gender': [gender],
        'diabetic': [diabetic_val],
        'smoker': [smoker_val],
        'region': [region]
    })

    # Predict using pipeline
    prediction = model.predict(input_data)
    claim_amount = round(prediction[0], 2)

    # Display result using a metric widget
    st.markdown("---")
    st.metric(label="Estimated Claim Amount (₹)", value=f"{claim_amount}")
    st.write("_This estimate is based on the trained regression pipeline and may differ from actual claim amounts._")
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")
