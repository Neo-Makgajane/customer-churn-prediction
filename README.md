# Customer Churn Prediction

Predicting which telecom customers will leave using Python, SQL and Linear Models.

## What is Churn?
Churn is when a customer leaves a company — e.g. moving from MTN to Vodacom, or cancelling Netflix.

It costs a company 5x more to find a new customer than to keep an old one, so companies want to predict who is about to leave, before they leave.

## What This Project Does
This project uses a telecom customer dataset to:
1. Clean and explore the data with Pandas
2. Find which factors make customers leave (contract type, monthly charges, tenure)
3. Build a Logistic Regression model (Linear Models) to predict churn
4. Measure how accurate the model is

## Tools Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Dataset
Telco Customer Churn dataset (Kaggle) — 7,043 customers with info on tenure, contract, charges, and whether they left.

## Results
Model Accuracy: 78.0% using Logistic Regression with tenure, MonthlyCharges and TotalCharges.
The model correctly predicts churn 78% of the time on unseen test data.

## Author
Neo Makgajane — BSc final year student, North-West University
