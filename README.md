 Payment Refund Churn Predictor
A machine learning pipeline that predicts whether a customer is likely to churn within 90 days of submitting a refund request — helping utility companies make smarter, data-driven refund approval decisions.

📌 Problem Statement
When a customer raises a refund request, it is often a signal of dissatisfaction. This project predicts the probability that the customer will churn within 90 days, and recommends whether to:

✅ AUTO_APPROVE the refund (high churn risk → retain the customer)
🔍 MANUAL_REVIEW (medium risk → investigate further)
❌ DENY / STANDARD_PROCESS (low risk → safe to decline)


🗂️ Project Structure
payment-churn-predictor/
│
├── Payment_churn.ipynb          # Main notebook (EDA, training, evaluation)
Features Used
FeatureDescriptionrefund_amountAmount requested for refundlast_bill_amountMost recent bill amountavg_bill_6mAverage bill over last 6 monthstenure_daysCustomer lifetime in daysfailed_payments_90dFailed payments in last 90 daysbilling_complaints_90dComplaints raised in last 90 daysdays_since_last_paymentRecency of last paymentrefund_reasonReason for the refund requestautopay_status_at_requestAutopay status at time of requestpayment_methodUPI / Netbanking / Card / eMandatecustomer_typeResidential / Commercial / IndustrialregionCustomer's geographic region
Engineered Features
FeatureFormularefund_ratiorefund_amount / last_bill_amountbill_spikelast_bill_amount / avg_bill_6mrefund_per_month_tenurenum_prior_refunds / (tenure_days / 30)payment_issue_scorefailed_payments_90d + (days_since_last_payment / 30)high_complaintBinary flag if complaints > 2

🤖 Model

Algorithm: XGBoost Classifier
Preprocessing: StandardScaler (numerical) + OneHotEncoder (categorical)
Pipeline: scikit-learn Pipeline + ColumnTransformer
Class Imbalance Handling: scale_pos_weight
Train/Test Split: Time-based (80/20) to mimic real-world deployment


📊 Results (on synthetic data)
MetricValueAUC-ROC0.957Accuracy90%Precision (churn)0.90Recall (churn)0.79

⚠️ Note: These metrics are on synthetic data. Real-world performance will vary — expect AUC in the 0.70–0.80 range with actual churn labels.
🚀 Getting Started
1. Clone the repository
bashgit clone https://github.com/your-username/payment-churn-predictor.git
cd payment-churn-predictor
2. Install dependencies
bashpip install -r requirements.txt
3. Run the notebook
Open Payment_churn.ipynb in Jupyter or VS Code and run all cells.
4. Run a prediction
pythonfrom predict import predict_churn_risk

result = predict_churn_risk({
    'refund_amount': 1850.0,
    'last_bill_amount': 3200.0,
    'tenure_days': 145,
    'failed_payments_90d': 3,
    'billing_complaints_90d': 4,
    'refund_reason': 'financial_hardship',
    'autopay_status_at_request': 'failed',
    # ... other fields
})

print(result)
# {'churn_probability': 0.9351, 'recommended_decision': 'AUTO_APPROVE', ...}

📦 Requirements
pandas
numpy
scikit-learn
xgboost
joblib

⚠️ Known Limitations

Currently trained on synthetic data — replace churned_90d with real outcome labels before production use
Dataset size is small (n=500) — real deployment needs significantly more samples
No probability calibration applied — threshold tuning recommended before business use


🛣️ Roadmap

 Replace synthetic target with real churn outcome labels
 Add SHAP explainability for individual predictions
 Add probability calibration (CalibratedClassifierCV)
 Wrap prediction function in a FastAPI endpoint
 Add cross-validation with TimeSeriesSplit


