# Customer Churn Prediction
Predicting which telecom customers will leave using Python, SQL and Linear Models.

## What is Churn?
Churn is when a customer leaves a company — e.g. moving from MTN to Vodacom, or cancelling Netflix.

It costs a company 5x more to find a new customer than to keep an old one, so companies want to predict who is about to leave, before they leave.

## What This Project Does
- Clean and explore the data with Pandas
- Use SQL queries to analyse churn by contract type, charges and tenure
- Visualise churn patterns with Matplotlib
- Build a Logistic Regression model to predict churn
- Measure how accurate the model is

## Tools Used
- Python
- Pandas
- SQL (SQLite)
- Scikit-learn
- Matplotlib

## Dataset
Telco Customer Churn dataset (Kaggle) — 7,043 customers with info on tenure, contract, charges, and whether they left.

## Key Findings
- Month-to-month customers churned at 42.7%, compared to 11.3% for one-year and 2.8% for two-year contracts
- Customers who churned paid more on average (74.44 vs 61.31 per month)
- Customers who churned stayed for a shorter time (18.0 months vs 37.7 months on average)

![Churn by Contract Type](churn_by_contract.png)
![Monthly Charges by Churn](monthly_charges_by_churn.png)

## Results
Model Accuracy: 78.0% using Logistic Regression with tenure, MonthlyCharges and TotalCharges. The model correctly predicts churn 78% of the time on unseen test data.

## Author
Neo Makgajane — BSc Computer Science, North-West University
