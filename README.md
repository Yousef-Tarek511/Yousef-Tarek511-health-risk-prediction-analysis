# health-risk-prediction-analysis
# 🫀 Cardiovascular Disease — Exploratory Data Analysis & Risk Profiling

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-4C72B0)
![Dataset](https://img.shields.io/badge/Cleaned%20Records-68%2C574%20Rows-brightgreen)

A comprehensive Data Analysis and Statistical Exploration project developed for the **Data Analysis Course** at **Helwan National University — Faculty of Computers and Information Technology (Fall 2026/2027)**.

---

## 📌 Project Overview

Cardiovascular diseases (CVDs) remain the leading cause of mortality globally, making early risk stratification from routine clinical and lifestyle records critical. This project executes an end-to-end **Data Analysis & Feature Engineering workflow** on ~70,000 patient medical records—covering outlier filtering, physiological validation, univariate and bivariate statistical analysis, clinical domain feature engineering, multicollinearity diagnostics, and predictive baseline preparation.

---

## 📊 Dataset & Data Cleaning Pipeline

The raw clinical dataset (~70,000 patient records) underwent rigorous domain-driven cleaning to remove physiologically impossible blood pressure readings (e.g., negative values or diastolic pressure exceeding systolic pressure) and extreme anthropometric anomalies, yielding **`cleaned_data.csv` (`68,574 rows × 12 columns`)**.

### Cleaned Dataset Schema (`cleaned_data.csv`)
| Category | Feature | Data Type | Description & Clinical Unit |
| :--- | :--- | :---: | :--- |
| **Demographics** | `age_years` | `int / float` | Patient age converted from days to years |
| **Demographics** | `gender` | `categorical` | Biological sex (`1`: Women, `2`: Men) |
| **Anthropometrics** | `height` | `int` | Standing height in centimeters (`cm`) |
| **Anthropometrics** | `weight` | `float` | Body weight in kilograms (`kg`) |
| **Vital Signs** | `ap_hi` | `int` | Systolic blood pressure (`mmHg`) |
| **Vital Signs** | `ap_lo` | `int` | Diastolic blood pressure (`mmHg`) |
| **Biomarkers** | `cholesterol` | `ordinal` | Total cholesterol level (`1`: Normal, `2`: Above Normal, `3`: Well Above Normal) |
| **Biomarkers** | `gluc` | `ordinal` | Blood glucose level (`1`: Normal, `2`: Above Normal, `3`: Well Above Normal) |
| **Lifestyle** | `smoke` | `binary` | Smoking status (`0`: Non-smoker, `1`: Smoker) |
| **Lifestyle** | `alco` | `binary` | Alcohol intake (`0`: No, `1`: Yes) |
| **Lifestyle** | `active` | `binary` | Regular physical activity (`0`: Inactive, `1`: Active) |
| **Target Variable** | `cardio` | `binary` | Presence of cardiovascular disease (`0`: Healthy, `1`: CVD Risk) |

---

## 🔍 Exploratory Data Analysis (EDA) & Key Findings

The EDA phase (`02_EDA.ipynb`) examined class balance, continuous physiological distributions, and conditional disease probabilities $P(\text{cardio}=1 \mid X)$ across clinical and behavioral cohorts.

### Physiological Metrics Comparison (`Healthy` vs. `CVD Risk`)
| Metric | Healthy (`0`) — Mean | Healthy (`0`) — Median | CVD Risk (`1`) — Mean | CVD Risk (`1`) — Median | Key Statistical Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Age (`age_years`)** | `51.69` | `52.0` | `54.93` | `56.0` | CVD risk rises noticeably after age 55 (`r = 0.24`) |
| **Systolic BP (`ap_hi`)** | `119.61` | `120.0` | `133.89` | `130.0` | Strongest single numerical differentiator (`+14.28 mmHg` mean shift) |
| **Diastolic BP (`ap_lo`)** | `78.13` | `80.0` | `84.55` | `80.0` | Elevated mean diastolic pressure in CVD-positive cohort |
| **Weight (`weight`)** | `71.58` | `70.0` | `76.72` | `75.0` | Higher body mass correlates positively with CVD prevalence |
| **Height (`height`)** | `164.51` | `165.0` | `164.32` | `165.0` | Virtually identical across classes; informative primarily via BMI |

### Core Analytical Insights
- **Balanced Target Distribution:** After cleaning, the target variable `cardio` remains evenly balanced between healthy individuals (`0`) and CVD-positive cases (`1`), eliminating class-imbalance distortion in downstream statistical tests and modeling.
- **Primary Clinical Drivers:** Systolic blood pressure (`ap_hi`), age (`age_years`, `r = 0.24`), and elevated cholesterol (`cholesterol`, `r = 0.22`) exhibit the strongest positive associations with cardiovascular risk.
- **Compounding Biomarker Risk:** Patients with `cholesterol = 3` (Well Above Normal) or elevated glucose (`gluc > 1`) show substantially higher conditional probability of CVD compared to baseline cohorts.

---

## 🛠️ Domain Feature Engineering & Diagnostics

In `03_Feature_Engineering.ipynb`, raw clinical measurements were transformed into medically grounded indicators and exported to `engineered_data.csv`:

1. **Body Mass Index (`bmi` & `bmi_category`):** Computed $\text{BMI} = \frac{\text{weight}}{(\text{height}/100)^2}$ and stratified patients into standard WHO weight categories (Underweight, Normal, Overweight, Obese).
2. **Hemodynamic Indicators (`pulse_pressure` & `map`):**
   - `pulse_pressure = ap_hi - ap_lo` to capture arterial stiffness.
   - `map = ap_lo + (ap_hi - ap_lo) / 3` (Mean Arterial Pressure) to measure average perfusion pressure across a cardiac cycle.
3. **AHA Blood Pressure Staging (`bp_category`):** Classified patients into clinical hypertension stages (`0`: Normal, `1`: Elevated, `2`: Stage 1 Hypertension, `3`: Stage 2 Hypertension) using ordered threshold logic.
4. **Interaction & Composite Risk Scoring (`age_x_ap_hi` & `clinical_risk_score`):** Captured the compounding effect of aging with elevated systolic pressure alongside an additive multi-factor risk index across cholesterol, glucose, smoking, hypertension, and obesity.
5. **Skewness & Multicollinearity Audit:**
   - Evaluated feature skewness prior to transformation, applying log-transformation (`bmi_log`) to correct right-skewness in raw BMI (`skew = 1.832`) while preserving naturally well-behaved distributions (`map` `skew = 0.541`).
   - Flagged high collinearity pairs (`|r| > 0.85`, such as `ap_hi` ↔ `map` at `0.91` and `bmi` ↔ `weight` at `0.86`) to guide feature selection before modeling.

---

## 📁 Repository Structure & Visual Artifacts

```text
├── data/
│   ├── cleaned_data.csv                  # Cleaned clinical dataset (68,574 × 12)
│   └── engineered_data.csv               # Enriched dataset with domain features
├── docs/
│   ├── target_distribution.png           # Class balance bar chart (cardio 0 vs. 1)
│   ├── continuous_metrics_boxplots.png   # Physiological distributions across classes
│   ├── categorical_risk_factors.png      # Conditional CVD risk by clinical/lifestyle factors
│   ├── engineered_features_dist.png      # Histograms & skewness checks for new features
│   └── feature_correlation_heatmap.png   # Full Pearson correlation matrix
├── notebooks/
│   ├── 01_Data_Cleaning.ipynb            # Anomaly filtering & physiological validation
│   ├── 02_EDA.ipynb                      # Univariate, bivariate & cohort risk analysis
│   ├── 03_Feature_Engineering.ipynb      # Clinical indices, transformations & collinearity
│   └── 04_Preprocessing_and_Modeling.ipynb # Feature selection & baseline classification
└── README.md
