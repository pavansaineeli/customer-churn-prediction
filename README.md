# Customer Churn Prediction

Predicts which telecom customers are likely to leave, with a Streamlit app.

## Data
IBM Telco Customer Churn sample dataset (7,043 customers), `data/telco.csv`.
Source: https://github.com/IBM/telco-customer-churn-on-icp4d

## Approach
- Blank `TotalCharges` values (new customers) set to 0
- Scaling and one-hot encoding inside a scikit-learn pipeline (avoids leakage)
- Logistic Regression vs Random Forest, compared by 5-fold CV on training data
- Class weights to handle imbalance

## Results (Random Forest, 20% held-out test set)
| Metric | Score |
|---|---|
| ROC-AUC | 0.841 |
| Churn recall | 0.78 |
| Churn precision | 0.54 |
| Accuracy | 0.76 |

Logistic Regression was nearly as good (CV ROC-AUC 0.845 vs 0.847).

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Limitations
- One sample dataset from a single company
- The app's score is not a calibrated probability, because of class weighting
- The app estimates total charges as tenure x monthly charges
#   c u s t o m e r - c h u r n - p r e d i c t i o n 
 
 #   c u s t o m e r - c h u r n - p r e d i c t i o n 

## Which customers leave
![Churn by contract](chart.png)
 
 **Live demo:** https://customer-churn-prediction-rfcqwyr7utzyvhe85zx6gw.streamlit.app/
