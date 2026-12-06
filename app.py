import streamlit as st
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)
import numpy as np
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction System")
st.write("Predict whether a customer is likely to leave the company.")

# Load trained model
@st.cache_resource
def load_model():
    model_path = (
        Path(__file__).parent
        / "models"
        / "final_churn_model.pkl"
    )
    return joblib.load(model_path)

try:
    model_package = load_model()

    model = model_package["model"]
    preprocessor = model_package["preprocessor"]
    threshold = model_package["threshold"]

    st.success("XGBoost model loaded successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# =====================================
# BUSINESS ANALYTICS DASHBOARD
# =====================================

@st.cache_data
def load_customer_data():
    data_path = (
        Path(__file__).parent
        / "outputs"
        / "cleaned_customer_churn.csv"
    )
    return pd.read_csv(data_path)


df = load_customer_data()

total_customers = len(df)

churned_customers = (df["Churn"] == "Yes").sum()

churn_rate = (
    churned_customers / total_customers
) * 100

average_monthly_charges = df["MonthlyCharges"].mean()

st.divider()

# =====================================
# BUSINESS OVERVIEW - CORPORATE KPI CARDS
# =====================================

st.divider()
st.header("Business Overview")

st.caption("A snapshot of customer performance and churn indicators.")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        '<div style="background-color:#F0F5FA; padding:18px; '
        'border-radius:12px; border-left:5px solid #1F4E79;">'
        '<p style="color:#526579; margin:0;">Total Customers</p>'
        f'<h2 style="color:#1F4E79; margin:8px 0 0 0;">{total_customers:,}</h2>'
        '</div>',
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        '<div style="background-color:#FFF3F0; padding:18px; '
        'border-radius:12px; border-left:5px solid #D95D39;">'
        '<p style="color:#526579; margin:0;">Churned Customers</p>'
        f'<h2 style="color:#D95D39; margin:8px 0 0 0;">{churned_customers:,}</h2>'
        '</div>',
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        '<div style="background-color:#FFF8E8; padding:18px; '
        'border-radius:12px; border-left:5px solid #D69E2E;">'
        '<p style="color:#526579; margin:0;">Overall Churn Rate</p>'
        f'<h2 style="color:#B7791F; margin:8px 0 0 0;">{churn_rate:.2f}%</h2>'
        '</div>',
        unsafe_allow_html=True
    )

with col4:
    st.markdown(
        '<div style="background-color:#EFF8F2; padding:18px; '
        'border-radius:12px; border-left:5px solid #268653;">'
        '<p style="color:#526579; margin:0;">Average Monthly Charges</p>'
        f'<h2 style="color:#268653; margin:8px 0 0 0;">${average_monthly_charges:.2f}</h2>'
        '</div>',
        unsafe_allow_html=True
    )

# =====================================
# CHURN ANALYTICS CHARTS
# =====================================

st.divider()
st.header("Customer Churn Analytics")

chart1, chart2 = st.columns(2)

# Chart 1: Churn Distribution

with chart1:
    st.subheader("Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    st.bar_chart(churn_counts)

# Chart 2: Churn by Contract

with chart2:
    st.subheader("Churn by Contract")

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100

    st.bar_chart(
        contract_churn[["No", "Yes"]]
    )

# =====================================
# ADDITIONAL CHURN ANALYTICS
# =====================================

chart3, chart4 = st.columns(2)

# Churn by Payment Method

with chart3:
    st.subheader("Churn by Payment Method")

    payment_churn = pd.crosstab(
        df["PaymentMethod"],
        df["Churn"],
        normalize="index"
    ) * 100

    st.bar_chart(payment_churn[["No", "Yes"]])

# Churn by Customer Tenure

with chart4:
    st.subheader("Churn by Customer Tenure")

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-72 Months"
        ],
        include_lowest=True
    )

    tenure_churn = pd.crosstab(
        df["TenureGroup"],
        df["Churn"],
        normalize="index"
    ) * 100

    st.bar_chart(tenure_churn[["No", "Yes"]])

# =====================================
# BUSINESS RECOMMENDATIONS
# =====================================

st.divider()
st.header("Business Recommendations")

st.write(
    "Key customer segments with higher churn rates "
    "and recommended retention strategies."
)

# Function to calculate churn rate

def get_churn_rate(condition):
    subset = df.loc[condition]

    if len(subset) == 0:
        return 0

    return (subset["Churn"] == "Yes").mean() * 100


# Calculate churn rates

contract_rate = get_churn_rate(
    df["Contract"] == "Month-to-month"
)

payment_rate = get_churn_rate(
    df["PaymentMethod"] == "Electronic check"
)

tenure_rate = get_churn_rate(
    df["tenure"] <= 12
)

internet_rate = get_churn_rate(
    df["InternetService"] == "Fiber optic"
)

# Display recommendations

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Month-to-Month Contract Churn",
        f"{contract_rate:.2f}%"
    )
    st.info(
        "Recommendation: Offer discounts and incentives "
        "to encourage customers to choose long-term contracts."
    )

    st.metric(
        "Electronic Check Payment Churn",
        f"{payment_rate:.2f}%"
    )
    st.info(
        "Recommendation: Encourage automatic payment "
        "methods and simplify the billing experience."
    )

with col2:
    st.metric(
        "New Customer Churn (0–12 Months)",
        f"{tenure_rate:.2f}%"
    )
    st.info(
        "Recommendation: Introduce onboarding support, "
        "welcome offers and early customer engagement."
    )

    st.metric(
        "Fiber Optic Customer Churn",
        f"{internet_rate:.2f}%"
    )
    st.info(
        "Recommendation: Investigate service quality, "
        "pricing and customer satisfaction."
    )

# =====================================
# MODEL PERFORMANCE DASHBOARD
# =====================================

st.divider()
st.header("Model Performance Dashboard")

st.caption(
    "XGBoost performance evaluated on the held-out test dataset "
    "using a prediction threshold of 0.40."
)

# Verified test evaluation metrics
accuracy = 78.64
precision = 59.00
recall = 64.00
f1 = 0.61
roc_auc = 0.845

# Display performance metrics
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Accuracy", f"{accuracy:.2f}%")

with col2:
    st.metric("Precision", f"{precision:.2f}%")

with col3:
    st.metric("Recall", f"{recall:.2f}%")

with col4:
    st.metric("F1-Score", f"{f1:.2f}")

with col5:
    st.metric("ROC-AUC", f"{roc_auc:.3f}")

st.info(
    "The model uses a 0.40 probability threshold to classify "
    "customers as likely to churn or stay."
)

# =====================================
# DOWNLOADABLE BUSINESS REPORTS
# =====================================

st.divider()
st.header("Downloadable Reports")

st.caption(
    "Export customer data and business analytics "
    "for further analysis and reporting."
)

col1, col2 = st.columns(2)

# Download cleaned customer dataset
with col1:
    st.subheader("Cleaned Customer Dataset")

    cleaned_csv = df.drop(
        columns=["TenureGroup"],
        errors="ignore"
    ).to_csv(index=False)

    st.download_button(
        label="Download Customer Dataset",
        data=cleaned_csv,
        file_name="cleaned_customer_churn.csv",
        mime="text/csv",
        use_container_width=True
    )

# Download churn analysis summary
with col2:
    st.subheader("Customer Churn Summary")

    summary_data = pd.DataFrame({
        "Metric": [
            "Total Customers",
            "Churned Customers",
            "Overall Churn Rate",
            "Average Monthly Charges",
            "Month-to-Month Churn",
            "Electronic Check Churn",
            "New Customer Churn",
            "Fiber Optic Churn"
        ],
        "Value": [
            total_customers,
            churned_customers,
            round(churn_rate, 2),
            round(average_monthly_charges, 2),
            round(contract_rate, 2),
            round(payment_rate, 2),
            round(tenure_rate, 2),
            round(internet_rate, 2)
        ]
    })

    summary_csv = summary_data.to_csv(index=False)

    st.download_button(
        label="Download Churn Summary",
        data=summary_csv,
        file_name="customer_churn_summary.csv",
        mime="text/csv",
        use_container_width=True
    )

# =====================================
# CONFUSION MATRIX VISUALIZATION
# =====================================

st.subheader("Confusion Matrix")

# Actual test results and saved model predictions
cm = np.array([
    [868, 167],
    [134, 240]
])

fig, ax = plt.subplots(figsize=(2, 2), dpi=50)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Churned", "Churned"]
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False,
    text_kw={"fontsize": 10}
)
ax.tick_params(
    axis="both",
    which="major",
    labelsize=2
)
ax.set_title("XGBoost Confusion Matrix", fontsize=3)
ax.set_xlabel("Predicted Result", fontsize=3)
ax.set_ylabel("Actual Result", fontsize=4)

ax.tick_params(axis="both", labelsize=7)

plt.tight_layout()

st.pyplot(fig)

plt.close(fig)

st.caption(
    "Evaluation on 1,409 held-out test customers "
    "using a probability threshold of 0.40."
)

# =====================================
# ROC CURVE VISUALIZATION
# =====================================

st.divider()
st.subheader("ROC Curve - XGBoost Model")

# Recreate the original held-out test split
X = df.drop(
    columns=["customerID", "Churn", "TenureGroup"],
    errors="ignore"
)

y = df["Churn"].map({"No": 0, "Yes": 1})

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Generate churn probabilities
X_test_processed = preprocessor.transform(X_test)

y_prob = model.predict_proba(X_test_processed)[:, 1]

# Calculate ROC values
fpr, tpr, thresholds_roc = roc_curve(y_test, y_prob)

roc_auc = roc_auc_score(y_test, y_prob)

# Plot ROC curve
fig, ax = plt.subplots(figsize=(4, 3), dpi=100)

ax.plot(
    fpr,
    tpr,
    label=f"XGBoost (AUC = {roc_auc:.3f})",
    linewidth=2
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1,
    label="Random Classifier"
)

ax.set_title("ROC Curve", fontsize=10)
ax.set_xlabel("False Positive Rate", fontsize=8)
ax.set_ylabel("True Positive Rate", fontsize=8)

ax.tick_params(axis="both", labelsize=7)

ax.legend(fontsize=7)
ax.grid(alpha=0.2)

plt.tight_layout()

st.pyplot(fig)

plt.close(fig)

st.caption(
    "ROC curve evaluated on the original held-out test dataset."
)

# =====================================
# FEATURE IMPORTANCE
# =====================================

st.divider()
st.header("XGBoost Feature Importance")

# Get feature names from the preprocessing pipeline
feature_names = preprocessor.get_feature_names_out()

# Get importance scores from the trained model
importance_values = model.feature_importances_

# Create feature importance DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Display the top 15 features
top_features = importance_df.sort_values(
    by="Importance",
    ascending=False
).head(15)

top_features = top_features.sort_values(
    by="Importance",
    ascending=True
)

# Plot feature importance
fig, ax = plt.subplots(figsize=(7, 5), dpi=100)

ax.barh(
    top_features["Feature"],
    top_features["Importance"]
)

ax.set_title("Top 15 Customer Churn Drivers", fontsize=11)
ax.set_xlabel("Feature Importance", fontsize=9)
ax.set_ylabel("Customer Features", fontsize=9)
ax.tick_params(axis="both", labelsize=7)

plt.tight_layout()

st.pyplot(fig)

plt.close(fig)

st.caption(
    "Feature importance represents the model's relative use of each feature. "
    "It does not establish causation."
)

# =====================================
# MODEL PERFORMANCE SUMMARY
# =====================================

st.divider()
st.header("Model Performance Summary")

st.markdown("""
### Selected Model: XGBoost Classifier

The XGBoost model was selected based on its performance
during model evaluation and threshold tuning.

**Evaluation Configuration**
- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Training records: 5,634
- Testing records: 1,409
- Train-test split: 80:20
- Classification threshold: 0.40

**Final Test Performance**
- Accuracy: 78.64%
- Precision: 59.00%
- Recall: 64.00%
- F1-Score: 0.61
- ROC-AUC: 0.845

**Business Interpretation**

The model correctly identified 240 customers who churned
in the held-out test dataset. It can support customer
retention teams in identifying customers who may be at
risk of leaving.

**Important Limitation**

Model predictions are estimates, not guarantees.
Feature importance and churn associations do not
establish cause-and-effect relationships.
""")

# Customer input form

st.header("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Personal Information")

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner?", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents?", ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12
        )

    with col2:
        st.subheader("Service Information")

        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.subheader("Contract and Billing")

    col3, col4 = st.columns(2)

    with col3:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col4:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=1000.0,
            step=10.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# Prediction

# =====================================
# CUSTOMER CHURN PREDICTION
# =====================================

if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    customer_df = pd.DataFrame([customer_data])
    processed_data = preprocessor.transform(customer_df)

    probability = model.predict_proba(processed_data)[0][1]
    prediction = "Yes" if probability >= threshold else "No"

    # Risk classification

    if probability < 0.20:
        risk_category = "Low Risk"
    elif probability < 0.40:
        risk_category = "Medium Risk"
    else:
        risk_category = "High Risk"

    # Prediction dashboard

    st.divider()
    st.header("Customer Churn Prediction Result")

    st.caption(
        "AI-powered customer retention assessment using the trained XGBoost model."
    )

    # Probability and risk cards

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Customer Risk Level",
            risk_category
        )

    # Probability gauge

    st.subheader("Churn Probability Gauge")
    st.progress(float(probability))

    st.write(
        f"Estimated probability of churn: **{probability * 100:.2f}%**"
    )

    # Prediction outcome

    if prediction == "Yes":

        st.error(
            "HIGH CHURN ALERT: This customer is predicted to churn."
        )

        st.markdown("### Recommended Retention Actions")

        st.write(
            "- Contact the customer with a personalized retention offer."
        )
        st.write(
            "- Review contract and monthly pricing options."
        )
        st.write(
            "- Identify possible service issues and improve customer support."
        )

    else:

        st.success(
            "LOW CHURN ALERT: This customer is predicted to stay."
        )

        st.markdown("### Recommended Actions")

        st.write(
            "- Continue monitoring customer satisfaction."
        )
        st.write(
            "- Maintain consistent service quality."
        )
        st.write(
            "- Encourage long-term customer engagement."
        )

    st.caption(
        "Note: Predictions are estimates based on historical customer data."
    )

    # =====================================
    # DOWNLOAD INDIVIDUAL PREDICTION REPORT
    # =====================================

    prediction_report = {
        **customer_data,
        "Churn Probability (%)": round(probability * 100, 2),
        "Churn Prediction": prediction,
        "Customer Risk Level": risk_category,
        "Decision Threshold": threshold
    }

    report_df = pd.DataFrame([prediction_report])

    st.download_button(
        label="Download Customer Prediction Report",
        data=report_df.to_csv(index=False).encode("utf-8"),
        file_name="individual_customer_churn_report.csv",
        mime="text/csv",
        use_container_width=True
    )
