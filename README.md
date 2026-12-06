
# Customer Churn Analysis and Prediction System

## Project Overview
An end-to-end Machine Learning project that analyzes customer churn patterns and predicts customers who are likely to discontinue a service.

The project combines Python, SQL, Machine Learning, and Streamlit to provide business insights and customer churn predictions.

## Dataset
- Dataset: IBM Telco Customer Churn
- Total Records: 7,043
- Features: 19 input features after preprocessing
- Target Variable: Churn

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- MySQL
- SQL
- Streamlit
- Joblib

## Project Workflow
1. Data cleaning and preprocessing
2. Exploratory Data Analysis (EDA)
3. Customer churn analysis using SQL
4. Machine Learning model development
5. Model comparison and threshold tuning
6. XGBoost model evaluation
7. Model serialization using Joblib
8. Interactive Streamlit dashboard
9. Individual customer churn prediction

## Model Performance

Selected Model: XGBoost

| Metric | Result |
|---|---:|
| Accuracy | 78.64% |
| Precision | 59.00% |
| Recall | 64.00% |
| F1-Score | 0.61 |
| ROC-AUC | 0.845 |

Classification threshold: 0.40

## Key Business Insights
- Month-to-month customers have a 42.71% churn rate.
- Electronic check customers have a 45.29% churn rate.
- Customers with 0–12 months of tenure have a 47.44% churn rate.
- Fiber optic customers have a 41.89% churn rate.

## Streamlit Application Features
- Business KPI dashboard
- Customer churn analytics
- Business recommendations
- Individual customer churn prediction
- Model performance dashboard
- Confusion matrix
- ROC curve
- Feature importance visualization
- Downloadable CSV reports

## How to Run the Project

Clone the repository and enter the project folder:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Customer_Churn_Analysis
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Future Enhancements
- Power BI interactive dashboard
- Model explainability using SHAP
- Automated model retraining
- Advanced customer retention recommendations

## Author
B.Tech Artificial Intelligence and Data Science
