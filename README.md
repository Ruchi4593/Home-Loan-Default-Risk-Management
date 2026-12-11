# Home Loan Default – Risk Management

## Project Overview

This project develops a machine learning-based risk assessment system to identify applicants who may default on a home loan.

The project analyses applicant information and historical credit behaviour to identify patterns associated with loan default. It compares multiple machine learning algorithms, optimizes the classification threshold and uses explainability techniques to understand influential factors.

The model is designed to support credit risk assessment and prioritize applications for additional review. It is not intended to make automatic loan approval or rejection decisions.

## Objectives

- Analyse applicant and historical credit information.
- Perform data cleaning, exploratory data analysis and feature engineering.
- Identify factors associated with loan default.
- Build and compare machine learning classification models.
- Optimize model performance using validation-based threshold selection.
- Interpret model predictions using feature importance and SHAP.
- Develop business insights and risk-management recommendations.

## Dataset

The project uses seven related Home Credit datasets:

- Application Train
- Bureau
- Bureau Balance
- Previous Application
- POS CASH Balance
- Credit Card Balance
- Installments Payments

**Dataset Scale:**

- Approximately 58.44 million source records.
- 307,511 applicants in the integrated dataset.
- 260 columns in the integrated dataset.
- Target variable: `TARGET`.

**Target Interpretation:**

- `0` – Non-defaulter
- `1` – Defaulter

The target distribution contains approximately 91.93% non-defaulters and 8.07% defaulters.

*Note: The original datasets are not included in this repository. Users should obtain the authorized source data separately.*

## Technologies and Libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- DuckDB
- PyArrow / Parquet
- Joblib
- Google Colab / Jupyter Notebook

## Project Workflow

1. Project setup and configuration
2. Data collection and understanding
3. Exploratory Data Analysis (EDA)
4. Data cleaning
5. Feature engineering
6. Data preprocessing
7. Machine learning model development
8. Model evaluation and comparison
9. Model optimization
10. Model explainability
11. Business insights and recommendations
12. Challenges and solutions
13. Project conclusion
14. Final verification

## Machine Learning Models

Four classification algorithms were developed and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

The models were evaluated using accuracy, precision, recall, F1-score, ROC-AUC and PR-AUC.

## Final Optimized Model Results

XGBoost was selected for further optimization. A classification threshold of 0.64 was selected using validation data.

**Performance on the independent test dataset:**

| Metric | Result |
|---|---:|
| Accuracy | 84.94% |
| Precision | 26.07% |
| Recall | 47.17% |
| F1-score | 33.58% |
| ROC-AUC | 78.49% |
| PR-AUC | 28.40% |

### Business Impact at Threshold 0.64

| Measure | Applicants |
|---|---:|
| Applicants assessed | 61,503 |
| Flagged as high risk | 8,982 |
| Defaulters correctly identified | 2,342 |
| Non-defaulters incorrectly flagged | 6,640 |
| Defaulters missed | 2,623 |
| Correctly identified non-defaulters | 49,898 |

These results demonstrate the trade-off between identifying potential defaulters and unnecessarily flagging non-defaulters.

## Model Explainability

Feature importance and SHAP analysis were used to understand the XGBoost model.

Some influential features included:

- `EXT_SOURCE_3`
- `EXT_SOURCE_2`
- `EXT_SOURCE_1`
- `CREDIT_GOODS_RATIO`
- `PREV_REFUSED_COUNT`
- Repayment-related features

The results describe model associations and should not be interpreted as proof of causation.

## Business Recommendations

- Prioritize high-risk applications for additional manual review.
- Verify applicant financial and credit information.
- Distinguish missing credit history from poor repayment behaviour.
- Monitor applicants who may be incorrectly classified.
- Conduct fairness and regulatory reviews.
- Maintain human oversight in lending decisions.
- Monitor model performance over time.

## Repository Contents

- `Home_Loan_Default_Risk_Management.ipynb` – Main Jupyter Notebook containing the complete project workflow, analysis, model development, evaluation and recommendations.
- `README.md` – Project overview, methodology, results and conclusions.

**Note:** Processed datasets, trained models, reports and visualizations were generated during the project but are not included in this GitHub repository.

## Limitations

- The dataset is imbalanced, which affects prediction performance.
- The optimized model still misses some actual defaulters.
- False-positive predictions may lead to unnecessary manual reviews.
- Sensitive features require careful fairness and regulatory assessment.
- Model performance should be validated on newer and independently collected data before any production use.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for home loan default risk assessment, covering large-scale data processing, exploratory analysis, feature engineering, model development, optimization, explainability and business recommendations.

It provided practical experience in applying machine learning techniques to a real-world financial risk management problem.

**Disclaimer:** This project is developed for educational and analytical purposes. Its predictions should not be used as the sole basis for lending decisions.
