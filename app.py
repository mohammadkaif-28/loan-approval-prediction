import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="💳",
    layout="wide"
)

# -------------------------------
# Custom CSS
# -------------------------------
st.markdown("""
    <style>
        .main {
            background-color: #f6f8fc;
        }

        .hero-box {
            background: linear-gradient(135deg, #1f4e79, #3a86ff);
            padding: 30px;
            border-radius: 18px;
            color: white;
            margin-bottom: 20px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.12);
        }

        .hero-title {
            font-size: 34px;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .hero-subtitle {
            font-size: 16px;
            opacity: 0.95;
        }

        .section-card {
            background: white;
            padding: 22px;
            border-radius: 16px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.07);
            margin-bottom: 18px;
        }

        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #1f4e79, #3a86ff);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 1rem;
            font-size: 18px;
            font-weight: 600;
        }

        .stButton > button:hover {
            color: white;
            opacity: 0.92;
        }

        .metric-box {
            background: #ffffff;
            padding: 15px;
            border-radius: 14px;
            text-align: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.06);
        }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Load saved objects
# -------------------------------
model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")
edu_encoder = joblib.load("label_encoder_education.pkl")
target_encoder = joblib.load("label_encoder_target.pkl")
ohe = joblib.load("onehot_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# -------------------------------
# Header
# -------------------------------
st.markdown("""
    <div class="hero-box">
        <div class="hero-title">💳 Loan Approval Prediction App</div>
        <div class="hero-subtitle">
            Enter applicant details and get an instant prediction of whether the loan may be approved.
        </div>
    </div>
""", unsafe_allow_html=True)

# -------------------------------
# Sidebar
# -------------------------------
with st.sidebar:
    st.title("About Project")
    st.write("""
    This app predicts loan approval using a trained Gaussian Naive Bayes model.
    
    Fill in the applicant information and click the button to check the prediction.
    """)
    st.markdown("---")
    st.subheader("Model Info")
    st.write("**Algorithm:** GaussianNB")
    st.write("**Scaling:** StandardScaler")
    st.write("**Encoding:** LabelEncoder + OneHotEncoder")
    st.markdown("---")
    st.caption("Made with Streamlit")

# -------------------------------
# Input Layout
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("📌 Applicant Information")

    applicant_income = st.number_input("Applicant Income", min_value=0.0, value=50000.0, step=1000.0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=20000.0, step=1000.0)
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    dependents = st.number_input("Dependents", min_value=0, max_value=10, value=1)
    education_level = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married"])
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("🏦 Financial & Loan Details")

    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)
    existing_loans = st.number_input("Existing Loans", min_value=0, max_value=10, value=1)
    dti_ratio = st.number_input("DTI Ratio", min_value=0.0, max_value=100.0, value=20.0, step=0.5)
    savings = st.number_input("Savings", min_value=0.0, value=100000.0, step=1000.0)
    collateral_value = st.number_input("Collateral Value", min_value=0.0, value=200000.0, step=1000.0)
    loan_amount = st.number_input("Loan Amount", min_value=0.0, value=150000.0, step=1000.0)
    loan_term = st.number_input("Loan Term (Months)", min_value=1, max_value=360, value=120)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("💼 Employment & Property Details")

col3, col4, col5 = st.columns(3)

with col3:
    employment_status = st.selectbox("Employment Status", ["Salaried", "Self-employed", "Unemployed"])

with col4:
    employer_category = st.selectbox("Employer Category", ["Private", "Government", "Business"])

with col5:
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

loan_purpose = st.selectbox("Loan Purpose", ["Car", "Education", "Home", "Personal"])

st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------
# Quick Summary Metrics
# -------------------------------
st.subheader("📊 Input Summary")

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f'<div class="metric-box"><h4>Income</h4><p>₹ {applicant_income:,.0f}</p></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-box"><h4>Loan Amount</h4><p>₹ {loan_amount:,.0f}</p></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric-box"><h4>Credit Score</h4><p>{credit_score}</p></div>', unsafe_allow_html=True)
with m4:
    st.markdown(f'<div class="metric-box"><h4>DTI Ratio</h4><p>{dti_ratio:.1f}%</p></div>', unsafe_allow_html=True)

st.write("")

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict Loan Approval"):
    input_data = pd.DataFrame([{
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Age": age,
        "Dependents": dependents,
        "Credit_Score": credit_score,
        "Existing_Loans": existing_loans,
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Education_Level": education_level,
        "Employment_Status": employment_status,
        "Marital_Status": marital_status,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Gender": gender,
        "Employer_Category": employer_category
    }])

    # Encode education
    input_data["Education_Level"] = edu_encoder.transform(input_data["Education_Level"])

    # One-hot encode selected columns
    cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
    encoded = ohe.transform(input_data[cols])

    encoded_df = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(cols),
        index=input_data.index
    )

    # Merge data
    input_data = pd.concat([input_data.drop(columns=cols), encoded_df], axis=1)

    # Feature engineering
    input_data["DTI_Ratio_sq"] = input_data["DTI_Ratio"] ** 2
    input_data["Credit_Score_sq"] = input_data["Credit_Score"] ** 2

    # Drop original columns used to create squared features
    input_data = input_data.drop(columns=["Credit_Score", "DTI_Ratio"])

    # Match training columns
    input_data = input_data.reindex(columns=feature_columns, fill_value=0)

    # Scale
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]
    result = target_encoder.inverse_transform([prediction])[0]

    st.markdown("---")
    st.subheader("🎯 Prediction Result")

    if str(result).lower() in ["yes", "approved", "1"]:
        st.success(f"✅ Loan Status: {result}")
        st.info("This applicant appears more likely to get loan approval based on the entered details.")
    else:
        st.error(f"❌ Loan Status: {result}")
        st.warning("This applicant appears less likely to get loan approval based on the entered details.")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:gray;'>Built with ❤️ using Streamlit | Loan Approval Prediction Project</p>",
    unsafe_allow_html=True
)