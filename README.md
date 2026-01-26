🚀 Customer Churn Prediction System (End-to-End ML Project)
📌 Problem Statement

Customer churn is a major business problem in subscription-based services.
This project builds an end-to-end Machine Learning system to predict whether a customer will churn based on demographic, service usage, and billing information.

📊 Dataset

Two real-world Telco datasets were merged using customerid

Final dataset size: 7043 rows, 26 columns

Target variable: churn (0 = No, 1 = Yes)

🧹 Data Processing & Feature Engineering

Merged multi-source datasets

Removed data leakage columns

Fixed incorrect data types (totalcharges)

Handled missing values using pipelines

Handled high-cardinality features:

Dropped: city, state, country

Used:

ColumnTransformer

Pipeline

StandardScaler

OneHotEncoder

Reduced feature explosion from 6000+ features → 48 features

🤖 Models Trained

Logistic Regression ✅ (Best)

Random Forest

Gradient Boosting

📈 Evaluation Metrics

Precision

Recall

F1-score

ROC-AUC

ROC Curve comparison

🏆 Best Model

Tuned Logistic Regression with class_weight="balanced"

ROC-AUC ≈ 0.84

Good bias–variance tradeoff (Train F1 ≈ Test F1)

🧠 Model Interpretation

Extracted feature importance from Logistic Regression coefficients

Key drivers of churn:

Contract type

Tenure

Monthly charges

Online services

🏗️ Project Structure
Customer-Churn-ML/
│
├── data/
│   ├── raw1.csv
│   ├── raw2.csv
│   ├── merged.csv
│   ├── final.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modeling.ipynb
│
├── models/
│   ├── best_model.pkl
│
├── app.py
├── requirements.txt
├── README.md

▶️ How to Run
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Run the Streamlit app
streamlit run app.py

🖥️ Using the Web App

Enter customer details in the UI

Click Predict Churn

The app will show:

Churn probability

Final prediction (Churn / No Churn)

📦 Output

Final trained model is saved at:

models/best_model.pkl

📊 Results Summary
Model	F1-score	ROC-AUC
Logistic Regression (Tuned)	~0.60	~0.84
Random Forest	~0.55	~0.83
Gradient Boosting	~0.57	~0.84
💼 Business Impact

Helps business identify customers likely to churn

Allows:

Targeted retention campaigns

Personalized offers

Reduced revenue loss

Model is:

Fast

Interpretable

Production-ready

🧠 Key ML Concepts Used

End-to-end ML pipelines

ColumnTransformer

Feature engineering

Handling high-cardinality categorical features

Bias–variance analysis

Hyperparameter tuning (GridSearchCV)

Model interpretation

🛣️ Future Improvements

Add:

XGBoost / LightGBM

SHAP explainability

Database integration

Deploy on:

Streamlit Cloud / Render / HuggingFace Spaces

Add:

User authentication

Batch prediction

💼 Resume Bullet (You can copy this)

Built an end-to-end Customer Churn Prediction system using Scikit-learn Pipelines and ColumnTransformer, handled high-cardinality features, compared multiple ML models, tuned Logistic Regression, and achieved ROC-AUC ≈ 0.84 with a production-ready ML pipeline and Streamlit app.

👨‍💻 Author

Rahul Singh
BE Artificial Intelligence & Data Science
