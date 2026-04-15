# 📊 Telco Customer Churn Prediction

## 📌 Project Overview

Customer churn is a major challenge for telecom companies. This project aims to predict whether a customer will churn (leave the service) using machine learning techniques.

The goal is to help businesses identify at-risk customers and take proactive measures to improve retention.

---

## 🎯 Objectives

* Analyze customer data to identify key churn factors
* Build machine learning models to predict churn
* Compare model performance
* Provide business insights for decision-making

---

## 📂 Dataset

* Source: Kaggle Telco Customer Churn Dataset
* Records: ~7000 customers
* Features include:

  * Customer demographics
  * Account information
  * Service usage
  * Billing details

---

## 🛠️ Tech Stack

* Python
* Pandas
* NumPy
* Matplotlib & Seaborn
* Scikit-learn
* Jupyter Notebook
* Visual Studio Code

---

## 🔍 Exploratory Data Analysis (EDA)

Key insights:

* 📉 Customers with **month-to-month contracts** are more likely to churn
* 💰 Higher **monthly charges** increase churn probability
* ⏳ Customers with **low tenure** churn more frequently
* 📄 Customers using **paperless billing** show higher churn trends

---

## 🧹 Data Preprocessing

* Handled missing values in `TotalCharges`
* Converted categorical variables into numerical using one-hot encoding
* Removed irrelevant columns (`customerID`)
* Prepared dataset for machine learning

---

## 🤖 Models Used

### 1. Logistic Regression

* Baseline model
* Accuracy: ~78%
* Low recall for churn class ❌

### 2. Logistic Regression (Balanced)

* Used `class_weight='balanced'`
* Accuracy: ~73%
* **Recall for churn: 80% ✅ (Best model)**

### 3. Random Forest

* Accuracy: ~79%
* Poor churn detection ❌

---

## 📊 Model Evaluation

| Model               | Accuracy | Recall (Churn=1) |
| ------------------- | -------- | ---------------- |
| Logistic Regression | 0.78     | 0.51             |
| Balanced Logistic   | 0.73     | **0.80**         |
| Random Forest       | 0.79     | 0.48             |

---

## 🏆 Final Model Selection

**Balanced Logistic Regression** was selected as the best model because:

* It significantly improves churn detection
* Recall is more important than accuracy in this business problem
* Helps identify more at-risk customers

---

## 💼 Business Insights

* Customers with short tenure are more likely to churn
* Flexible contracts (month-to-month) increase churn risk
* High monthly charges correlate with higher churn
* Early customer engagement is critical for retention

---

## 🚀 Future Improvements

* Hyperparameter tuning
* Use advanced models (XGBoost, Gradient Boosting)
* Deploy model using Streamlit
* Build a real-time churn prediction dashboard

---

## 📁 Project Structure

```
telco-churn-project/
│
├── data/
├── notebooks/
│   └── eda.ipynb
├── src/
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

```bash
# Clone repo
git clone <your-repo-link>

# Navigate
cd telco-churn-project

# Create virtual environment
python -m venv venv

# Activate
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run notebook
jupyter notebook
```

---

## 🙌 Conclusion

This project demonstrates how machine learning can be applied to solve real-world business problems like customer churn. By focusing on recall rather than just accuracy, we can better identify customers at risk and help businesses take preventive action.

---

## ⭐ If you found this useful, give it a star!
