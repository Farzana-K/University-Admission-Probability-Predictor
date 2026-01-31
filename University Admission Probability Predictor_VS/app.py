import streamlit as st
import pickle
import numpy as np
import pandas as pd
import base64
import os

st.set_page_config(
    page_title="University Admission Predictor",
    layout="centered"
)

def add_bg_from_local(image_file):
    if not os.path.exists(image_file):
        st.error("Background image not found!")
        st.stop()
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url(data:image/png;base64,{encoded});
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg_from_local("background_image.png")

try:
    with open("tree.model.pkl", "rb") as f: model = pickle.load(f)
    with open("le_maj.pkl", "rb") as f: le_major = pickle.load(f)
    with open("le_spec.pkl", "rb") as f: le_specialization = pickle.load(f)
    with open("le_prog.pkl", "rb") as f: le_program = pickle.load(f)
    with open("le_dep.pkl", "rb") as f: le_department = pickle.load(f)
    with open("le_year.pkl", "rb") as f: le_year = pickle.load(f)
    with open("le_ugclg.pkl", "rb") as f: le_ugclg = pickle.load(f)
    with open("le_uni.pkl", "rb") as f: le_univ = pickle.load(f)
    with open("scaler.pkl", "rb") as f: scaler = pickle.load(f)
except Exception as e:
    st.error(f"Asset loading error: {e}")
    st.stop()

st.markdown("<h1 style='text-align:center; color:white;'>🎓 University Admission Predictor</h1>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# -------------------------------
# Dropdown Inputs using trained encoder classes
# -------------------------------

major = st.selectbox("Major", le_major.classes_)
specialization = st.selectbox("Specialization", le_specialization.classes_)
program = st.selectbox("Program", le_program.classes_)
department = st.selectbox("Department", le_department.classes_)  # You trained dep encoder on program column earlier
term_year = st.selectbox("Term & Year", le_year.classes_)
ug_college = st.selectbox("UG College", le_ugclg.classes_)
univ_name = st.selectbox("University Name", le_univ.classes_)

# Numeric Inputs remain same
greV = st.number_input("GRE Verbal", min_value=0)
greQ = st.number_input("GRE Quant", min_value=0)
greA = st.number_input("GRE AWA", min_value=0.0)
toefl = st.number_input("TOEFL Score", min_value=0)
researchExp = st.number_input("Research Experience (months)", min_value=0)
industryExp = st.number_input("Industry Experience (months)", min_value=0)
internExp = st.number_input("Internship (months)", min_value=0)
journalPubs = st.number_input("Journal Publications", min_value=0)
confPubs = st.number_input("Conference Publications", min_value=0)
cgpa = st.number_input("CGPA", min_value=0.0)

if st.button("Predict Admission"):
    try:
        major_enc = le_major.transform([major])[0]
        spec_enc = le_specialization.transform([specialization])[0]
        prog_enc = le_program.transform([program])[0]
        dep_enc = le_department.transform([department])[0]
        year_enc = le_year.transform([term_year])[0]
        ug_enc = le_ugclg.transform([ug_college])[0]
        univ_enc = le_univ.transform([univ_name])[0]

        input_data = np.array([[greV, greQ, greA, toefl, internExp, industryExp, researchExp, journalPubs, confPubs, cgpa,
                                major_enc, spec_enc, prog_enc, dep_enc, year_enc, ug_enc, univ_enc]])

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)

        if prediction[0] == 1:
            st.success("Admission Likely ✅")
        else:
            st.error("Admission Unlikely ❌")

    except Exception as e:
        st.error(f"Prediction error: {e}")

