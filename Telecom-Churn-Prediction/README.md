# Telecom Customer Churn Prediction (PRCL-0017)

An end-to-end machine learning project that predicts customer churn for a telecom service provider, from SQL data extraction to churn probabilities, risk scores, a churn flag and retention tiers.

**Headline finding:** the available features contain **no predictive signal** for churn. Every model performs at the level of random guessing (ROC-AUC about 0.50), and this was verified with a shuffled-label control, bootstrap confidence intervals and a lift analysis. The scores should not be used to allocate retention budget with this data.

---

## Business problem

The company wants to identify customers who may leave and support retention campaigns. Project goals:

1. Identify customer details and usage patterns associated with churn
2. Predict churn probability and create churn risk scores
3. Predict a CHURN-FLAG (YES = 1 / NO = 0)
4. Use the predictions to prioritize customers for retention campaigns

## Data

- **Source:** MySQL database `project_telecom`, table `telecom_churn_data`
- **Size:** 243,553 customers x 14 columns (the project brief mentioned 1,000 records; the database holds the full table and no smaller version exists)
- **Target:** `churn` (1 = churned, 0 = stayed), overall churn rate 20.05%
- **Features:** telecom partner, gender, age, state, city, pincode, registration date, number of dependents, estimated salary, calls made, SMS sent, data used
- `customer_id` is an identifier and was not used as a feature

## Approach

| Step | What was done |
|---|---|
| 1. Load | Connected to MySQL with SQLAlchemy and pandas (password entered at runtime with `getpass`, never stored) |
| 2. Understand | Shape, dtypes, nulls, duplicates, churn distribution, date range |
| 3. Quality checks | Found negative values in `calls_made`, `sms_sent` and `data_used` (8.04% of rows). Treated as data-entry errors, set to NaN and imputed with the median inside the pipeline. Confirmed the invalid rows had the same churn rate as valid rows (20.6% vs 20.0%) |
| 4. EDA | Churn rate by category and by decile of each numeric feature; Chi-square with Cramer's V; Spearman correlation |
| 5. Feature engineering | `tenure_days`, usage totals and ratios, salary per dependent, registration timing, pincode zone, age group; signal test with gradient boosting and a shuffled-label control |
| 6. Preprocessing | Stratified 80/20 split, median imputation, scaling, one-hot encoding, all fitted on training data only (no leakage) |
| 7. Modelling | Dummy baseline, Logistic Regression, Random Forest, Histogram Gradient Boosting, with class-imbalance handling |
| 8. Evaluation | ROC curves, confusion matrix, bootstrap 95% CI, lift by risk decile |
| 9. Scoring | Out-of-fold churn probability, risk score (0-100), CHURN-FLAG and retention tiers for every customer |
| 10. Conclusions | Business summary, limitations and data recommendations |

## Key results

| Metric | Value |
|---|---|
| Baseline accuracy (always predict "no churn") | 79.95% |
| Best test ROC-AUC (Logistic Regression) | 0.5050 |
| ROC-AUC 95% CI (bootstrap) | [0.4986, 0.5109] (includes 0.50) |
| Out-of-fold ROC-AUC (all customers) | 0.5007 |
| Shuffled-label control ROC-AUC | about 0.503 (same as real model) |
| Churn rate, High-risk tier vs Low-risk tier | 20.05% vs 19.98% |
| Churn rate, CHURN-FLAG = YES vs NO | 20.09% vs 20.04% |
| Highest-risk decile lift | about 1.03 |

**Why this matters:** accuracy alone would have looked fine (the dummy model reaches about 80%), so models were judged on ROC-AUC, precision, recall and lift. Targeting the "high-risk" customers reaches churners at the same rate as contacting customers at random.

## Conclusions

- Churn rates differ by less than 1 percentage point across every category and every decile of every numeric feature.
- Feature engineering (tenure, usage ratios) did not change this.
- The data appears synthetic or randomly generated: every state pairs with every city, and pincodes are random.
- **Recommendation:** do not use these scores to drive retention spending. Collect richer data first.

**Data that would likely help:** plan or contract type and price, billing amounts and payment delays, complaints and customer-service calls, network quality, month-on-month change in usage, competitor offers or port-out requests, and the actual churn date.

## Repository contents

```
.
├── PRCL-0017_Telecom_Churn.ipynb   # full analysis notebook
└── README.md
```

## How to run

1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn scipy sqlalchemy pymysql
   ```
2. Open the notebook in Jupyter and run the first cell. It asks for the database password at runtime.
3. The database is access-restricted. Without access, the notebook cannot reload the raw data, but all results and outputs are saved inside the notebook for review.

## Tech stack

Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, SQLAlchemy, MySQL, Jupyter

## Author

**Elakya**: Data Science / Business Analyst candidate. SQL, Excel, Power BI, Python, machine learning.
