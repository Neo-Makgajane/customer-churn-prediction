# Customer Churn Prediction
# By Neo Makgajane
# Predicts which telecom customers will leave using Python, SQL and Linear Models

import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load the data
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)

print("Dataset shape:", df.shape)
print(df.head())

# 2. Clean the data
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()

# 3. Explore with SQL
conn = sqlite3.connect(':memory:')
df.to_sql('customers', conn, index=False)

print("\n--- SQL: Churn rate by contract type ---")
query1 = """
SELECT Contract,
       COUNT(*) AS total_customers,
       ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) * 100, 1) AS churn_rate_percent
FROM customers
GROUP BY Contract
"""
print(pd.read_sql(query1, conn))

print("\n--- SQL: Average charges and tenure by churn ---")
query2 = """
SELECT Churn,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
       ROUND(AVG(tenure), 1) AS avg_tenure_months
FROM customers
GROUP BY Churn
"""
print(pd.read_sql(query2, conn))

# 4. Graphs
# Graph 1: Churn by contract type
df.groupby(['Contract', 'Churn']).size().unstack().plot(kind='bar')
plt.title('Churn by Contract Type')
plt.xlabel('Contract')
plt.ylabel('Number of Customers')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('churn_by_contract.png')
plt.close()

# Graph 2: Monthly charges by churn
df.boxplot(column='MonthlyCharges', by='Churn')
plt.title('Monthly Charges by Churn')
plt.suptitle('')
plt.xlabel('Churn')
plt.ylabel('Monthly Charges')
plt.tight_layout()
plt.savefig('monthly_charges_by_churn.png')
plt.close()

print("\nGraphs saved: churn_by_contract.png, monthly_charges_by_churn.png")

# 5. Prepare data for model
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

X = df[['tenure', 'MonthlyCharges', 'TotalCharges']]
y = df['Churn']

# 6. Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Build the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 8. Check how good it is
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy*100:.1f}%")
print("This means the model correctly predicts churn", f"{accuracy*100:.1f}% of the time")
