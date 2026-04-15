import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# -------------------------------
# Load Data
# -------------------------------
def load_data(path):
    return pd.read_csv(path)


# -------------------------------
# Preprocess Data
# -------------------------------
def preprocess(df):
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    df = df.drop('customerID', axis=1, errors='ignore')
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df = pd.get_dummies(df, drop_first=True)
    return df


# -------------------------------
# Split Data
# -------------------------------
def split_data(df):
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    return train_test_split(X, y, test_size=0.2, random_state=42)


# -------------------------------
# Train Models
# -------------------------------
def train_models(X_train, y_train):
    models = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    models['Logistic Regression'] = lr

    # Balanced Logistic Regression
    lr_bal = LogisticRegression(max_iter=1000, class_weight='balanced')
    lr_bal.fit(X_train, y_train)
    models['Balanced Logistic Regression'] = lr_bal

    # Random Forest
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf

    return models


# -------------------------------
# Evaluate Models
# -------------------------------
def evaluate_models(models, X_test, y_test):
    for name, model in models.items():
        print(f"\n===== {name} =====")
        y_pred = model.predict(X_test)
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print(classification_report(y_test, y_pred))


# -------------------------------
# Save Best Model
# -------------------------------
def save_model(model, filename='model.pkl'):
    pickle.dump(model, open(filename, 'wb'))
    print(f"\nBest model saved as {filename}")


# -------------------------------
# Main
# -------------------------------
def main():
    df = load_data('data/telco_churn.csv')
    df = preprocess(df)

    X_train, X_test, y_train, y_test = split_data(df)

    models = train_models(X_train, y_train)

    evaluate_models(models, X_test, y_test)

    # Select best model (Balanced Logistic)
    best_model = models['Balanced Logistic Regression']
    save_model(best_model)


if __name__ == "__main__":
    main()