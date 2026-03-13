import streamlit as st
import numpy as np
import pickle
import os

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Loan Eligibility Prediction",
    page_icon="🏦",
    layout="centered"
)

# -------------------------------------------------
# SESSION STATE FOR THEME
# -------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"

# -------------------------------------------------
# THEME VARIABLES
# -------------------------------------------------
if st.session_state.theme == "dark":
    BG = "#0b0f19"
    CARD = "rgba(255, 255, 255, 0.08)"
    TEXT = "#ffffff"
    SUBTEXT = "#c7c7c7"
    ACCENT = "#22c55e"
    BORDER = "rgba(255,255,255,0.15)"
else:
    BG = "#f4f6fb"
    CARD = "#ffffff"
    TEXT = "#0f172a"
    SUBTEXT = "#475569"
    ACCENT = "#2563eb"
    BORDER = "#e5e7eb"

# -------------------------------------------------
# GLOBAL CSS (REAL BACKGROUND CHANGE)
# -------------------------------------------------
st.markdown(f"""
<style>
html, body, [data-testid="stApp"] {{
    background-color: {BG};
}}

.main {{
    background-color: {BG};
}}

.glass-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 20px;
    padding: 30px;
    backdrop-filter: blur(14px);
    box-shadow: 0 20px 40px rgba(0,0,0,0.25);
}}

h1 {{
    color: {TEXT};
    text-align: center;
    font-weight: 800;
}}

.subtitle {{
    color: {SUBTEXT};
    text-align: center;
    margin-bottom: 25px;
    font-size: 18px;
}}

label {{
    color: {SUBTEXT} !important;
    font-weight: 500;
}}

.stButton > button {{
    background: {ACCENT};
    color: white;
    border-radius: 12px;
    height: 3.2em;
    font-size: 18px;
    font-weight: 600;
    border: none;
    width: 100%;
}}

.stButton > button:hover {{
    opacity: 0.9;
}}

.theme-toggle {{
    display: flex;
    justify-content: center;
    margin-bottom: 20px;
}}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# THEME TOGGLE BUTTON
# -------------------------------------------------
st.markdown("<div class='theme-toggle'>", unsafe_allow_html=True)
if st.button("🌙 Toggle Light / Dark Theme"):
    toggle_theme()
    st.rerun()
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------
# TITLE
# -------------------------------------------------
st.markdown("<h1>🏦 Loan Eligibility Prediction</h1>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Instant loan approval check using Machine Learning</div>",
    unsafe_allow_html=True
)

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model_path = os.path.join("model", "loan_model.pkl")

if not os.path.exists(model_path):
    st.error("❌ Model file not found")
    st.stop()

with open(model_path, "rb") as f:
    model = pickle.load(f)

# -------------------------------------------------
# INPUT CARD
# -------------------------------------------------
st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.number_input("Dependents", 0, 5, 0)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])

with col2:
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    income = st.number_input("Applicant Income", min_value=0, value=5000)
    loan_amount = st.number_input("Loan Amount", min_value=0, value=100)
    credit = st.selectbox("Credit History", ["Good", "Bad"])

st.write("")

# -------------------------------------------------
# ENCODE INPUT
# -------------------------------------------------
data = np.array([[
    1 if gender == "Male" else 0,
    1 if married == "Yes" else 0,
    dependents,
    1 if education == "Graduate" else 0,
    1 if self_employed == "Yes" else 0,
    income,
    loan_amount,
    1 if credit == "Good" else 0
]])

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
if st.button("Predict Loan Status"):
    if income == 0 or loan_amount == 0:
        st.warning("⚠️ Income and Loan Amount must be greater than 0")
    else:
        pred = model.predict(data)[0]
        prob = model.predict_proba(data)[0][1] * 100

        if pred == 1:
            st.success(f"✅ Loan Approved  \n📊 Probability: {prob:.2f}%")
        else:
            st.error(f"❌ Loan Rejected  \n📊 Probability: {prob:.2f}%")

st.markdown("</div>", unsafe_allow_html=True)
