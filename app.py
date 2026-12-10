
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="LoanGuard AI", page_icon="🏦", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("loan_default_model.pkl")
    config = joblib.load("loan_feature_config.pkl")
    return model, config

model, config = load_artifacts()
num_feats = config["numeric_features"]
cat_feats = config["categorical_features"]
threshold = config.get("threshold", 0.5)

st.title("🏦 LoanGuard AI")
st.markdown("Estimate the **probability of loan default** from applicant details. "
            "Educational prototype — not a substitute for real credit underwriting.")

with st.form("loan_form"):
    st.subheader("Applicant Details")
    c1, c2, c3 = st.columns(3)

    with c1:
        income = st.number_input("Annual income (₹)", 10_000, 10_000_000, 500_000, step=10_000)
        age    = st.number_input("Age", 21, 80, 35)
        exp    = st.number_input("Years of work experience", 0, 60, 10)
        cur_job= st.number_input("Years in current job", 0, 40, 3)
        cur_house = st.number_input("Years in current house", 0, 40, 10)

    with c2:
        married = st.selectbox("Marital status", ["single", "married"])
        house   = st.selectbox("House ownership", ["rented", "owned", "norent_noown"])
        car     = st.selectbox("Car ownership", ["yes", "no"])

    with c3:
        profession = st.selectbox("Profession",
            ["software_developer","mechanical_engineer","civil_servant","physician",
             "technical_writer","flight_attendant","architect","designer",
             "economist","analyst","politician","librarian","statistician",
             "surgeon","dentist","chef","police_officer","lawyer","artist",
             "comedian","magistrate","engineer","geologist","hotel_manager","other"])
        state = st.selectbox("State",
            ["maharashtra","tamil_nadu","west_bengal","andhra_pradesh","bihar",
             "madhya_pradesh","karnataka","telangana","gujarat","uttar_pradesh",
             "kerala","haryana","punjab","odisha","rajasthan","delhi","assam","other"])
        city = st.text_input("City", "mumbai")

    submitted = st.form_submit_button("🔮 Predict Default Risk")

if submitted:
    # Build a single-row dataframe matching training schema
    row = {f: np.nan for f in num_feats + cat_feats}
    row.update({
        "Income": income, "Age": age, "Experience": exp,
        "CURRENT_JOB_YRS": cur_job, "CURRENT_HOUSE_YRS": cur_house,
        "Married/Single": married, "House_Ownership": house,
        "Car_Ownership": car, "Profession": profession,
        "STATE": state, "CITY": city.lower().strip(),
        # Engineered
        "Is_Married": int(married == "married"),
        "Owns_House": int(house == "owned"),
        "Owns_Car":   int(car == "yes"),
        "ExperienceRatio": exp / (age + 1),
        "JobStability":    cur_job / (exp + 1),
        "HouseStability":  cur_house / (age + 1),
        "IncomePerExp":    income / (exp + 1),
        "IncomeBand":      int(np.digitize(income, np.linspace(10_000, 10_000_000, 11))),
    })

    X_input = pd.DataFrame([row])[num_feats + cat_feats]
    prob = float(model.predict_proba(X_input)[0, 1])
    decision = "HIGH RISK — Recommend Decline" if prob >= threshold else "LOW RISK — Recommend Approve"

    st.markdown("### Prediction")
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of Default", f"{prob*100:.1f}%")
    c2.metric("Threshold", f"{threshold*100:.0f}%")
    c3.metric("Risk Band", "High" if prob >= 0.6 else "Medium" if prob >= threshold else "Low")

    if prob >= threshold:
        st.error(f"⚠️ {decision}")
    else:
        st.success(f"✅ {decision}")
    st.progress(min(prob, 1.0))
    st.caption("Prototype model — do not use for real lending decisions.")
