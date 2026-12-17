# AI-Based Customer Spending Prediction

**AI & ML internship project | Proposed repository under Nexvia Technologies naming convention**  
**Author:** MD Yash Johar Ali

## Project overview
A beginner-friendly supervised classification demonstration placing customers into Low, Medium or High spending categories from demographic and purchasing inputs.

> **Important:** This repository uses **synthetic demonstration data generated in Python**, not real customer data. The spending labels are derived from a programmed score plus random noise. Evaluation metrics do not establish performance on real customers.

## Objective and technology
Complete a representative ML pipeline involving data inspection, cleaning, five EDA charts, preprocessing, two models, evaluation, and example predictions.

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook.

## Repository files
- `customer_spending_prediction.py`: complete executable workflow, creates datasets/plots/model metrics.
- `customer_spending_eda.ipynb`: notebook running the same workflow, with notes and outputs created when run.
- `customer_data_raw.csv` and `customer_data_cleaned.csv`: generated demonstration datasets.
- `01_...png` to `06_...png`: five EDA charts and one confusion matrix.
- `model_comparison.csv`: actual test-set metrics.
- `feature_importance.csv`: relative model coefficient magnitude or tree importance.
- `Business_Insight_Report.pdf`: project write-up.

## Run
Install dependencies using: `pip install -r requirements.txt`  
Then execute: `python customer_spending_prediction.py`  
Run the notebook with Jupyter Notebook if preferred.

## Inputs and label
Inputs: `Age`, `Annual_Income`, `Visits_Per_Month`, `Average_Basket_Value`, `Discount_Usage`, `Online_Share`.  
Target: `Spending_Category` (Low, Medium, High). The target is excluded from the predictors.

## Preparation
Remove exact duplicates, fill selected missing values, perform 80/20 stratified train-test split. Scale/impute numerical columns and one-hot encode discount usage in a fit-on-train-only preprocessing pipeline.

## Machine learning models
Logistic Regression and Decision Tree. Classification is evaluated on a held-out 20% test set using accuracy, macro-precision, macro-recall, macro-F1, and a confusion matrix.

### Test results on synthetic data
| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.815 | 0.817 | 0.815 | 0.803 |
| Decision Tree | 0.593 | 0.603 | 0.593 | 0.594 |

## EDA observations
1. The three target classes were constructed to be approximately equally represented.
2. Income values cover a wide simulated range.
3. Average basket values vary within each spending category.
4. Income and basket size can be explored jointly, without implying causation.
5. Raw numeric correlations alone do not prove which variables cause consumer behavior.

## Model interpretation
See `feature_importance.csv`. For logistic regression, entries are mean absolute transformed-feature coefficients, not causal influences. A sample prediction is printed by the script.

## Limitations
Generated data and rule-derived target definitions are educational only. A real deployment requires licensed/consented data, temporal validation, bias and privacy review, drift monitoring, and business testing. The code is not deployed or connected to real consumers.

## Author
MD Yash Johar Ali  
GitHub: https://github.com/mdyashjoharali
