import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model
model = joblib.load("rf_model.pkl")
label1 = joblib.load("le1.pkl")
label2= joblib.load("le2.pkl")
label3= joblib.load("le3.pkl")
scaler= joblib.load("scaler.pkl")


st.title("Price Prediction App")
st.write("Fill in the car details below to predict the price:")

# --- User Inputs ---
company = st.selectbox("Select Company", ['toyota', 'honda', 'bmw', 'audi', 'chevrolet', 'nissan', 'mazda'])  # Example values
body_style = st.selectbox("Body Style", ['sedan', 'hatchback', 'wagon', 'suv'])
engine_type = st.selectbox("Engine Type", ['dohc', 'ohc', 'ohcf', 'rotor'])
num_cylinders = st.number_input("Number of Cylinders")

wheel_base = st.number_input("Wheel Base (in inches)", min_value=80.0, max_value=130.0, value=100.0)
length = st.number_input("Length (in inches)", min_value=140.0, max_value=210.0, value=170.0)
horsepower = st.number_input("Horsepower", min_value=50.0, max_value=300.0, value=100.0)
avg_mileage = st.number_input("Average Mileage (kmpl)", min_value=5.0, max_value=40.0, value=18.0)

company=label1.transform([company])[0]
body_style=label2.transform([body_style])[0]
engine_type=label3.transform([engine_type])[0]

  # Assumes you saved this


# --- Predict ---
if st.button("Predict Price"):
    prediction = model.predict(scaler.transform([[company,body_style,engine_type,num_cylinders,wheel_base,length,horsepower,avg_mileage]]))[0]
    st.success(f"Estimated  Price: ₹ {prediction}")
