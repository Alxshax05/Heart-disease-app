#using streamlit to creat web app
import streamlit as st
import pandas as pd
import pickle

# load model files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
model_feature_name = pickle.load(open("model_feature_name.pkl", "rb"))
with open("model_feature_name.pkl", "rb") as file:
    model_feature_name = pickle.load(file)

categorical_cols = [
    'Gender', 'ChestPainType', 'FastingBS', 'RestingECG',
    'ExerciseAngina', 'ST_Slope', 'MajorVessels', 'Thalassemia'
]

numerical_cols = [
    'Age', 'Cholestrol', 'RestingBP', 'MaxHR', 'ST_Depression'
]

st.set_page_config(page_title="Heart Disease Prediction")

st.title("Heart Disease Prediction App")
st.write("This app predicts the likelihood of heart disease based on patient health data.")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    Age = st.number_input("Age", 20, 100, 45)
    Gender = st.selectbox("Gender", ["Male", "Female"])
    ChestPainType = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
    RestingBP = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    Cholestrol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)

with col2:
    FastingBS = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
    RestingECG = st.selectbox("Resting ECG Results", [0, 1, 2])
    MaxHR = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
    ExerciseAngina = st.selectbox("Exercise-Induced Angina", [0, 1])
    ST_Depression = st.number_input("ST Depression", 0.0, 6.0, 1.0, step=0.1)
    ST_Slope = st.selectbox("ST Slope", [0, 1, 2])
    MajorVessels = st.selectbox("Major Vessels (0-3)", [0, 1, 2, 3])
    Thalassemia = st.selectbox("Thalassemia (1-3)", [1, 2, 3])

Gender = 1 if Gender == "Male" else 0

input_dict = {
    'Age': Age,
    'Gender': Gender,
    'ChestPainType': ChestPainType,
    'RestingBP': RestingBP,
    'Cholestrol': Cholestrol,
    'FastingBS': FastingBS,
    'RestingECG': RestingECG,
    'MaxHR': MaxHR,
    'ExerciseAngina': ExerciseAngina,
    'ST_Depression': ST_Depression,
    'ST_Slope': ST_Slope,
    'MajorVessels': MajorVessels,
    'Thalassemia': Thalassemia
}

input_df = pd.DataFrame([input_dict])

input_encoded = pd.get_dummies(
    input_df,
    columns=categorical_cols,
    drop_first=True
)

input_encoded = input_encoded.reindex(
    columns=model_feature_name,
    fill_value=0
)

input_encoded[numerical_cols] = scaler.transform(input_encoded[numerical_cols])

st.markdown("---")

if st.button("Predict Heart Disease"):
    prediction = model.predict(input_encoded)[0]

    if prediction == 1:
        st.error("High risk of heart disease")
    else:
        st.success("No sign of heart disease")