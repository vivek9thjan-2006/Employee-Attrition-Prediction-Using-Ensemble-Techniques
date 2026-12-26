# Employee Attrition Prediction Using Ensemble Techniques

### 👥 Team: Neural Nexus
1. **Ranit Ghosh**
2. **Rittik Das**
3. **Soumyadeep Das**
4. **Vivek Majumder**

---

## 📌 Project Overview
This project identifies employees who are likely to leave an organisation (`Attrition`: Yes/No). Turnover brings recruitment and onboarding costs and a loss of institutional knowledge, so early identification supports targeted retention.

The main model is **GradientBoostingClassifier**, benchmarked against **Random Forest**, **XGBoost** and **AdaBoost**.

---

## 📂 Project Structure

```
Employee-Attrition-Prediction-Ensemble/
│
├── data/
│   └── raw/
│       └── HR_Employee_Attrition.csv              <- 1,470 employees x 35 columns
│
├── notebooks/
│   ├── 01_exploratory_data_analysis_1.ipynb
│   ├── 02_rf_fe1_domain_derived_features.ipynb
│   ├── 03_xgb_fe1_domain_derived_features.ipynb
│   ├── 04_gb_fe1_domain_derived_features.ipynb    <- Main model
│   └── 05_ada_fe1_domain_derived_features.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

Running the notebooks also creates `reports/` (figures and metadata) and `models/` (saved pipelines).

---

## ⚙️ Environment Setup & Execution

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt

# 5. Start Jupyter and run the notebooks in numerical order
jupyter notebook
```

On macOS or Linux, activate with `source .venv/bin/activate`.

---

## 🔬 Method
- **Data:** no missing values or duplicates. 237 of 1,470 employees (16.12%) left.
- **Dropped columns:** `EmployeeCount`, `Over18`, `StandardHours` (constant) and `EmployeeNumber` (ID).
- **Feature engineering:** 7 row-wise features, such as income per year of experience and overall satisfaction.
- **Split:** stratified 75% training, 25% test (368 employees, 59 leavers).
- **Imbalance:** SMOTE inside the pipeline, so it is applied to training folds only.
- **Tuning:** randomised search (20 candidates, 5-fold CV, ROC-AUC).

---

## 📊 Key Results (Held-Out Test Set, Default 0.50 Threshold)

| Model | CV ROC-AUC (tuned) | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|-------|--------------------|--------------|----------|-----------|--------|----|
| Gradient Boosting (baseline) | - | 0.8229 | 0.8832 | 0.8077 | 0.3559 | 0.4941 |
| **Gradient Boosting (tuned)** | 0.8096 | 0.7892 | 0.8804 | 0.7586 | 0.3729 | 0.5000 |
| Random Forest (tuned) | 0.8187 | 0.8182 | 0.8696 | 0.8235 | 0.2373 | 0.3684 |
| XGBoost (tuned) | 0.8265 | 0.8259 | 0.8804 | 0.8261 | 0.3220 | 0.4634 |
| AdaBoost (tuned) | 0.8304 | 0.8160 | 0.8533 | 0.5510 | 0.4576 | 0.5000 |

Precision, recall and F1 refer to employees who left.

---

## 🔍 Key Insights
- Employees working overtime left at 30.5%, compared with 10.4% for others.
- Sales Representatives had the highest attrition rate (39.8%).
- AdaBoost had the best cross-validation ROC-AUC and the highest tuned recall. XGBoost had the highest tuned test ROC-AUC.
- For Gradient Boosting, tuning did not improve test ROC-AUC (0.8229 to 0.7892).

## ⚠️ Limitations
- Recall is low at the 0.50 threshold: even the best tuned model misses more than half of the leavers.
- Results come from one test split with only 59 leavers, so small differences between models may be chance.
- The patterns are associations, not proof of cause.
- Predictions should support conversations with employees, not decide anything about them automatically.

## 🚀 Future Work
Threshold tuning with cross-validation, a combined model comparison and SHAP explanations.
