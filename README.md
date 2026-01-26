# 🚀 Customer Churn Prediction System (End-to-End ML Project)

## 📌 Problem Statement

Customer churn is a major business problem in subscription-based services.  
This project builds an **end-to-end Machine Learning system** to predict whether a customer will churn based on demographic, service usage, and billing information.

---

## 📊 Dataset

- Two real-world Telco datasets were merged using `customerid`
- Final dataset size: **7043 rows, 26 columns**
- Target variable:
  - `churn = 1` → Customer will churn  
  - `churn = 0` → Customer will not churn  

---

## 🧹 Data Processing & Feature Engineering

- Merged multi-source datasets
- Removed data leakage columns
- Fixed incorrect data types (`totalcharges`)
- Handled missing values using pipelines
- Handled high-cardinality features:
  - Dropped: `city`, `state`, `country`
- Used:
  - `ColumnTransformer`
  - `Pipeline`
  - `StandardScaler`
  - `OneHotEncoder`
- Reduced feature explosion from **6000+ features → 48 features**

---

## 🤖 Models Trained

- Logistic Regression ✅ (Best)
- Random Forest
- Gradient Boosting

---

## 📈 Evaluation Metrics

- Precision
- Recall
- F1-score
- ROC-AUC
- ROC Curve comparison

---

## 🏆 Best Model

- **Tuned Logistic Regression with `class_weight="balanced"`**
- ROC-AUC ≈ **0.84**
- Good bias–variance tradeoff (**Train F1 ≈ Test F1**)

---

## 🧠 Model Interpretation

- Extracted feature importance from Logistic Regression coefficients
- Key drivers of churn:
  - Contract type
  - Tenure
  - Monthly charges
  - Online services

---

## 🏗️ Project Structure
```
customer-churn-prediction-ml/
│
├── data/
│ ├── Telco_customer_churn_1.csv
│ ├── Telco_customer_churn_2.csv
│ ├── merged.csv
│
├── notebooks/
│ ├── 01_eda.ipynb
│ ├── 02_preprocessing.ipynb
│ └── 03_modeling.ipynb
│
├── models/
│ └── best_model.pkl
│
├── app.py
├── requirements.txt
└── README.md
```
---

## ▶️ How to Run

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```
## 2️⃣ Run the Streamlit app
```bash
streamlit run app.py
```
## 🖥️ Using the Web App

Enter customer details in the UI

Click Predict Churn

The app will show:

Churn probability

Risk level (High / Medium / Low)

Final prediction (Churn / No Churn)

Explanation: Why this prediction? Online services

---
## 📦 Output
```bash
models/best_model.pkl
```
## 📊 Results Summary
| Model                       | F1-score | ROC-AUC |
| --------------------------- | -------- | ------- |
| Logistic Regression (Tuned) | ~0.60    | ~0.84 ✅ |
| Random Forest               | ~0.55    | ~0.83   |
| Gradient Boosting           | ~0.57    | ~0.84   |
---

## 💼 Business Impact

Helps business identify customers likely to churn

Enables:

Targeted retention campaigns

Personalized offers

Reduced revenue loss

Final system is:

⚡ Fast

🧠 Interpretable

🏭 Production-ready

---
## 🧠 Key ML Concepts Used

End-to-end ML pipelines

ColumnTransformer

Feature engineering

Handling high-cardinality categorical features

Bias–variance analysis

Hyperparameter tuning (GridSearchCV)

Model interpretation

Explainable AI

---
## 👨‍💻 Author

Rahul Singh

BE Artificial Intelligence & Data Science

India 🇮🇳

---
