# Customer Churn Prediction
# By Neo Makgajane
# Predicts which telecom customers will leave using Linear Models

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load the data
# Telco Customer Churn dataset from Kaggle
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)

print("Dataset shape:", df.shape)
print(df.head())

# 2. Clean the data
# TotalCharges has some blank spaces, turn them into numbers
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()

# Turn Yes/No into 1/0 for the model
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Pick the simple columns we understand first
# tenure = how long customer stayed, MonthlyCharges = how much they pay
X = df[['tenure', 'MonthlyCharges', 'TotalCharges']]
y = df['Churn']

# 3. Split into train and test
# Train = we teach the model, Test = we check if it learned
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Build the model - this is Logistic Regression from Linear Models!
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Check how good it is
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy*100:.1f}%")
print("This means the model correctly predicts churn", f"{accuracy*100:.1f}% of the time")
