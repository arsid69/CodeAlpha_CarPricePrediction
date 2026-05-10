# Car Price Prediction with Machine Learning

> **CodeAlpha Internship — Task 3**  
> Predicting used-car selling prices using regression models trained on real market data.

---

## Overview

This project builds and compares four machine learning regression models to predict the **selling price of used cars** in the Indian market. The dataset contains 301 records with features such as showroom price, kilometers driven, fuel type, transmission, and ownership history.

The complete workflow — EDA, feature engineering, model training, evaluation, and interpretation — is documented in a single Jupyter Notebook.

---

## Dataset

| Property | Detail |
|---|---|
| File | `car data.csv` |
| Rows | 301 |
| Columns | 9 |
| Target | `Selling_Price` (Lakhs INR) |
| Missing values | None |

**Features used for modelling:**

| Feature | Type | Description |
|---|---|---|
| `Car_Age` | Numeric | Derived from `Year` (2024 − Year) |
| `Present_Price` | Numeric | Current showroom price (Lakhs INR) |
| `Driven_kms` | Numeric | Total kilometres driven |
| `Fuel_Type` | Categorical | Petrol / Diesel / CNG |
| `Selling_type` | Categorical | Dealer / Individual |
| `Transmission` | Categorical | Manual / Automatic |
| `Owner` | Ordinal | Number of previous owners |

> `Car_Name` was dropped (too many unique values, not useful for regression).

---

## Project Structure

```
Task 3/
├── car data.csv                        # Raw dataset
├── CodeAlpha_CarPricePrediction.ipynb  # Main notebook
└── README.md
```

---

## Notebook Sections

| # | Section | Description |
|---|---|---|
| 1 | Imports | pandas, numpy, matplotlib, seaborn, sklearn |
| 2 | Load & Preview | head, shape, dtypes, describe, null check |
| 3 | EDA | Distribution plots, countplots, correlation heatmap, scatter plots |
| 4 | Feature Engineering | Car_Age creation, label encoding |
| 5 | Preprocessing | Train/test split (80/20, random_state=42) |
| 6 | Model Training | Fit & evaluate 4 models |
| 7 | Model Comparison | R² bar chart across all models |
| 8 | Best Model Deep Dive | Actual vs Predicted plot + Feature Importance |
| 9 | Conclusion | Key findings and business insight |

---

## Models & Results

| Model | MAE | RMSE | R² Score |
|---|---|---|---|
| Linear Regression | 1.222 | 1.879 | 0.8467 |
| Decision Tree | 0.848 | 1.435 | 0.9106 |
| Random Forest | 0.644 | 0.982 | 0.9581 |
| **Gradient Boosting** ✅ | **0.548** | **0.884** | **0.9661** |

**Winner: Gradient Boosting Regressor** — R² of **0.9661**, explaining ~96.6% of variance in selling price.

---

## Key Findings

1. **Present_Price** is the single most predictive feature — the higher the showroom price, the higher the resale value.
2. **Car_Age** is the second strongest predictor; depreciation is steep in the first few years.
3. **Driven_kms** has a moderate negative correlation with selling price.
4. **Fuel_Type** matters — diesel cars command a premium in the Indian used-car market.
5. Ensemble models (Random Forest, Gradient Boosting) significantly outperform Linear Regression because car pricing involves non-linear interactions between features.

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/arsid69/CodeAlpha_CarPricePrediction.git
cd CodeAlpha_CarPricePrediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn notebook

# Launch notebook
jupyter notebook CodeAlpha_CarPricePrediction.ipynb
```

---

## Dependencies

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualisations |
| `scikit-learn` | ML models, preprocessing, metrics |

---

## Author

**Arsalan Durrani**  
CodeAlpha Machine Learning Internship — Task 3
