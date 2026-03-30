import streamlit as st
import joblib 
import pandas as pd
import numpy as np
model=joblib.load("model.pkl")
st.title("Disease prediction app")
st.write("Enter patient details to predict Alzheimer's disease risk.")
mmse=st.number_input("MMSE Score",0.0, 30.0, 15.0)
adl=st.number_input("ADL Score",0.0, 10.0, 5.0)
functional=st.number_input("Functional Assessment", 0.0, 10.0, 5.0)
memory = st.number_input("Memory Complaints",0.0, 10.0, 2.0)
behavior = st.number_input("Behavioral Problems", 0.0, 10.0, 2.0)
st.sidebar.title("Model Info")
st.sidebar.write("Model: XGBoost")
st.sidebar.write("Accuracy: 95%")
st.sidebar.write("AUC: 0.96")
if st.button("Predict"):
    input_data= np.array([[functional, adl, mmse, memory, behavior]])
    prob=model.predict_proba(input_data)[0][1]
    st.progress(int(prob * 100))
    st.write(f"Prediction Probability:{ prob*100:.1f}")
    if prob>0.3:
        st.error("⚠️ High Risk - Medical consultation recommended")
    else:
        st.success("✅ Low Risk - No immediate concern")
