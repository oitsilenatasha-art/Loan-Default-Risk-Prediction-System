# 🏦 LoanGuard AI — Loan Default Risk Prediction

> Predict the probability that a loan applicant will default, so a bank can make smarter lending decisions.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

**LoanGuard AI** is an end-to-end machine learning project that estimates the **probability of default** for loan applicants from a set of simple features (income, age, years of experience, profession, location, house/car ownership, and employment stability).

The project follows a full data science workflow:

1. **Business understanding** — defining the credit-risk problem
2. **Data inspection & cleaning** — outliers, impossible values, duplicates
3. **Exploratory Data Analysis** — class balance, income/age distributions, geographic and occupational patterns
4. **Feature engineering** — stability ratios, income bands, ownership flags
5. **Model training** — Logistic Regression and Random Forest with class imbalance handling
6. **Evaluation** — ROC-AUC, precision, recall, F1, threshold tuning
7. **Interpretation** — feature importance
8. **Deployment** — interactive Streamlit app

---

## 📂 Dataset

**File:** `CSE bank data project 1.csv`

| Column | Type | Description |
|---|---|---|
| `Income` | int | Annual income (₹) |
| `Age` | int | Applicant age |
| `Experience` | int | Years of work experience |
| `Married/Single` | cat | Marital status |
| `House_Ownership` | cat | rented / owned / norent_noown |
| `Car_Ownership` | cat | yes / no |
| `Profession` | cat | Job title (~40 categories) |
| `CITY` | cat | City |
| `STATE` | cat | Indian state |
| `CURRENT_JOB_YRS` | int | Years in current job |
| `CURRENT_HOUSE_YRS` | int | Years in current house |
| `Risk_Flag` | int | **Target** — 1 = default risk, 0 = safe |

The target is imbalanced (**~12–13% positive**), so the project uses `class_weight="balanced"`, stratified splits, and metrics appropriate for imbalanced classification.

---

## 🧠 What Was Built

### 1. Data Cleaning
- Removed the `Id` column
- Normalised text (lowercase, stripped bracketed city/state annotations like `Tiruchirappalli[10]`)
- Capped `Income` at the 99th percentile to neutralise extreme outliers
- Fixed impossible combinations (`Experience > Age − 16`, `CURRENT_JOB_YRS > Experience`, `CURRENT_HOUSE_YRS > Age`)

### 2. Feature Engineering
- **Stability ratios:** `ExperienceRatio`, `JobStability`, `HouseStability`
- **Income:** `IncomePerExp`, `IncomeBand` (quantile-based)
- **Flags:** `Is_Married`, `Owns_House`, `Owns_Car`

### 3. Models Compared

| Model | Handling |
|---|---|
| Logistic Regression | `class_weight="balanced"`, `max_iter=500` |
| Random Forest | 100 trees, depth 8, `class_weight="balanced"` |

Each model was:
- Evaluated with **5-fold stratified cross-validation** (ROC-AUC)
- Trained and tested on a **stratified 80/20 split**
- Compared on **ROC-AUC, accuracy, precision, recall, and F1**

### 4. Evaluation Artifacts
- Confusion matrix
- ROC curve + AUC
- Classification report
- Feature-importance plot (top 20)
- Precision/Recall/F1-vs-threshold curve

### 5. Deployment
The full `Pipeline` (preprocessor + model) is saved with `joblib` and served via **Streamlit**.

---

## 🚀 Streamlit App

The app allows a user to enter applicant details and returns:

- **Probability of default** (0–100 %)
- **Recommendation** — *Approve* vs *Decline* (based on a tuned threshold)
- **Risk band** — Low / Medium / High

### Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
