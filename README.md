# Diabetes Disease Progression Prediction

An end-to-end healthcare data analysis and regression modelling pipeline built on the scikit-learn Diabetes dataset (originally completed as **Task 4** of a data project at **Thiranex**). The script checks data quality, runs exploratory data analysis (EDA), trains and compares four regression models, evaluates feature importance, and generates visual charts, a metrics CSV, and a formatted Word report.

## Overview

`healthcare_project.py` executes a complete batch pipeline in a single script:

1. **Data Loading & Quality Checks** — Loads the 442-patient Diabetes dataset via `sklearn.datasets.load_diabetes(as_frame=True)` and counts missing values and duplicate rows.
2. **Exploratory Data Analysis (EDA)** — Computes Pearson correlations, groups patients into `Low`, `Medium`, and `High` progression tertiles via `pd.qcut`, and saves five diagnostic plots to `charts/`.
3. **Model Training & Evaluation** — Splits data 80/20 (`random_state=42`), fits four regressors (`LinearRegression`, `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`), computes test `R2`, `RMSE`, `MAE`, and 5-fold cross-validation `R2`, and exports `model_results.csv`.
4. **Best-Model Diagnostics** — Selects the top model by test `R2`, plots actual-vs-predicted and residual charts, and computes permutation feature importance (`n_repeats=20`).
5. **Automated Report Generation** — Compiles problem statement, dataset summary, embedded charts, model comparison table, findings, and limitations into `Healthcare_Report.docx`.

## Features

- **Data quality verification** for missing values and duplicate records.
- **8 automated visualizations** saved as PNGs in [`charts/`](charts):
  - `01_target_distribution.png` — Histogram & KDE of progression scores with mean marker
  - `02_target_correlation.png` — Horizontal bar chart of Pearson correlation with progression
  - `03_correlation_heatmap.png` — Full feature-and-target correlation matrix
  - `04_top_factor_scatter.png` — Regression scatter plots for `bmi`, `s5`, and `bp`
  - `05_bmi_by_risk.png` — BMI boxplots across Low, Medium, and High progression risk groups
  - `06_model_comparison.png` — Test R² comparison across the four models
  - `07_actual_vs_predicted.png` — Actual vs. predicted scatter and residual plot for the best test model
  - `08_feature_importance.png` — Permutation feature importance on the held-out test set
- **Tabular model evaluation** exported to [`model_results.csv`](model_results.csv).
- **Formatted DOCX report** exported to [`Healthcare_Report.docx`](Healthcare_Report.docx) via `python-docx`.

## Tech Stack

- **Language:** Python 3
- **Data & Numerics:** `numpy`, `pandas`
- **Machine Learning:** `scikit-learn` (`LinearRegression`, `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `permutation_importance`, `cross_val_score`)
- **Visualization:** `matplotlib` (`Agg` backend), `seaborn`
- **Reporting:** `python-docx`

## Prerequisites

- Python 3.10+ (compatible with Python 3.x)
- `pip`

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/pandixdev-n/Real-world-Data-Project-Finance-Health-or-Retail-.git
   cd Real-world-Data-Project-Finance-Health-or-Retail-
   ```

2. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Configuration

No environment variables, API keys, or external data downloads are required. The dataset is bundled inside `scikit-learn`, and output paths (`charts/`, `model_results.csv`, `Healthcare_Report.docx`) are relative to the repository root.

## Usage

Run the pipeline from the repository root:

```bash
python healthcare_project.py
```

The script prints the evaluation summary table (`model_results.csv` contents) and key summary statistics to stdout, and writes/overwrites:

- `charts/01_target_distribution.png` through `charts/08_feature_importance.png`
- `model_results.csv`
- `Healthcare_Report.docx`

## Results

Recorded output from [`model_results.csv`](model_results.csv):

| Model | Test R² | RMSE | MAE | 5-Fold CV R² |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.476 | 52.675 | 42.703 | 0.446 |
| Random Forest | 0.459 | 53.530 | 43.522 | 0.444 |
| Linear Regression | 0.453 | 53.853 | 42.794 | 0.482 |
| Ridge Regression | 0.419 | 55.474 | 46.139 | 0.410 |

- **Top Test Model:** `Gradient Boosting` (`n_estimators=150`, `learning_rate=0.05`, `max_depth=2`) achieved the highest held-out test R² (`0.476`), while `Linear Regression` achieved the highest 5-fold cross-validation R² (`0.482`).
- **Key Predictors:** BMI (`bmi`) and log serum triglycerides (`s5`) are the primary drivers of predicted progression; HDL (`s3`) shows a negative correlation with disease progression.

## Visualizations

| Model Comparison | Actual vs. Predicted & Residuals |
|---|---|
| ![Model Comparison](charts/06_model_comparison.png) | ![Actual vs Predicted](charts/07_actual_vs_predicted.png) |

| Feature Correlations | Permutation Feature Importance |
|---|---|
| ![Target Correlation](charts/02_target_correlation.png) | ![Feature Importance](charts/08_feature_importance.png) |

## Project Structure

```text
.
├── .gitignore
├── Healthcare_Report.docx       # Generated Word report with embedded charts & findings
├── LICENSE                      # MIT License
├── README.md                    # Project documentation
├── charts/                      # Generated EDA and model evaluation PNG charts
│   ├── 01_target_distribution.png
│   ├── 02_target_correlation.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_top_factor_scatter.png
│   ├── 05_bmi_by_risk.png
│   ├── 06_model_comparison.png
│   ├── 07_actual_vs_predicted.png
│   └── 08_feature_importance.png
├── healthcare_project.py        # End-to-end data, modelling, and report pipeline
├── model_results.csv            # Evaluation metrics for all four models
└── requirements.txt             # Python package dependencies
```

## Testing & Verification

There is currently no automated unit test suite in this repository. You can verify script syntax and regenerate outputs with:

```bash
python -m py_compile healthcare_project.py
python healthcare_project.py
```

## Limitations

- **Small sample size:** 442 patient records limits model generalization.
- **Pre-scaled features:** All 10 baseline predictors in `load_diabetes` are mean-centred and scaled, representing relative rather than raw clinical units.
- **Missing clinical context:** No lifestyle, medication, or longitudinal treatment variables are present.
- **Not clinically validated:** With an MAE of ~42.7 points on the progression scale, predictions are suited for risk screening trends rather than exact individual clinical prognoses.

## Contributing

Contributions are welcome. Fork the repository, create a feature branch, make your changes, and open a pull request with a clear description of what was updated and verified.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
