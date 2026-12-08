"""
Task 4: Real-world Data Project - Healthcare
Predicting diabetes disease progression from patient records.
Dataset : Diabetes dataset (scikit-learn): 442 real patients, 10 baseline measurements
          (age, sex, bmi, bp, s1-s6 blood serum tests). Target = disease progression
          one year after baseline (higher = worse). Features are mean-centred and scaled.
Pipeline: load -> clean/check -> EDA -> model training -> evaluation -> insights.
Outputs : charts/*.png, model_results.csv, Healthcare_Report.docx
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from docx import Document
from docx.shared import Inches, Pt

sns.set_theme(style="whitegrid"); os.makedirs("charts", exist_ok=True)
NAMES = {"age": "Age", "sex": "Sex", "bmi": "BMI", "bp": "Blood Pressure", "s1": "Total Cholesterol (s1)",
         "s2": "LDL (s2)", "s3": "HDL (s3)", "s4": "Cholesterol/HDL ratio (s4)",
         "s5": "Log serum triglycerides (s5)", "s6": "Blood Glucose (s6)"}

# 1. LOAD & CLEAN
d = load_diabetes(as_frame=True); df = d.frame.rename(columns={"target": "progression"})
X, y = df.drop(columns="progression"), df["progression"]
missing, dups = int(df.isnull().sum().sum()), int(df.duplicated().sum())

# 2. EDA
plt.figure(figsize=(7, 4.5)); sns.histplot(y, bins=25, kde=True, color="#2563eb")
plt.axvline(y.mean(), color="red", ls="--", label=f"Mean = {y.mean():.0f}"); plt.legend()
plt.title("Distribution of Disease Progression Score"); plt.xlabel("Progression")
plt.tight_layout(); plt.savefig("charts/01_target_distribution.png", dpi=140); plt.close()

corr = df.corr(); tcorr = corr["progression"].drop("progression").sort_values()
plt.figure(figsize=(8, 5)); tcorr.plot(kind="barh", color=["#ef4444" if v < 0 else "#2563eb" for v in tcorr])
plt.title("Correlation of Each Factor with Disease Progression"); plt.xlabel("Pearson r")
plt.tight_layout(); plt.savefig("charts/02_target_correlation.png", dpi=140); plt.close()

plt.figure(figsize=(9, 7)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 8})
plt.title("Correlation Heatmap"); plt.tight_layout(); plt.savefig("charts/03_correlation_heatmap.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for a, f in zip(ax, ["bmi", "s5", "bp"]):
    sns.regplot(x=df[f], y=y, ax=a, scatter_kws={"alpha": .4, "s": 18}, line_kws={"color": "red"})
    a.set_title(f"{NAMES[f]} vs Progression")
plt.tight_layout(); plt.savefig("charts/04_top_factor_scatter.png", dpi=130); plt.close()

df["risk_group"] = pd.qcut(y, 3, labels=["Low", "Medium", "High"])
plt.figure(figsize=(7, 4.5)); sns.boxplot(x="risk_group", y="bmi", data=df, palette="Blues", hue="risk_group", legend=False)
plt.title("BMI by Progression Risk Group"); plt.tight_layout(); plt.savefig("charts/05_bmi_by_risk.png", dpi=140); plt.close()

# 3. MODELLING
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
models = {"Linear Regression": LinearRegression(), "Ridge Regression": Ridge(alpha=1.0),
          "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=42),
          "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, random_state=42)}
rows, preds = [], {}
for n, m in models.items():
    m.fit(Xtr, ytr); p = m.predict(Xte); preds[n] = p
    rows.append({"Model": n, "R2": r2_score(yte, p), "RMSE": np.sqrt(mean_squared_error(yte, p)),
                 "MAE": mean_absolute_error(yte, p), "CV R2 (5-fold)": cross_val_score(m, X, y, cv=5, scoring="r2").mean()})
res = pd.DataFrame(rows).set_index("Model").round(3); res.to_csv("model_results.csv"); print(res)
best = res["R2"].idxmax(); bp = preds[best]

plt.figure(figsize=(7, 4.5)); res["R2"].plot(kind="bar", color="#2563eb"); plt.ylabel("R2 (test)")
plt.title("Model Comparison"); plt.xticks(rotation=15); plt.tight_layout(); plt.savefig("charts/06_model_comparison.png", dpi=140); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].scatter(yte, bp, alpha=.6); lim = [yte.min(), yte.max()]; ax[0].plot(lim, lim, "r--")
ax[0].set(xlabel="Actual", ylabel="Predicted", title=f"Actual vs Predicted ({best})")
ax[1].scatter(bp, yte - bp, alpha=.6); ax[1].axhline(0, color="r", ls="--")
ax[1].set(xlabel="Predicted", ylabel="Residual", title="Residual Plot")
plt.tight_layout(); plt.savefig("charts/07_actual_vs_predicted.png", dpi=130); plt.close()

pi = permutation_importance(models[best], Xte, yte, n_repeats=20, random_state=42)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values()
plt.figure(figsize=(8, 5)); imp.plot(kind="barh", color="#10b981")
plt.title(f"Feature Importance ({best}, permutation)"); plt.tight_layout(); plt.savefig("charts/08_feature_importance.png", dpi=140); plt.close()
topf = imp.sort_values(ascending=False).index[:3].tolist()
r = res.loc[best]

# 4. REPORT
doc = Document(); doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(11)
doc.add_heading("Real-world Data Project: Healthcare", 0)
doc.add_paragraph("Predicting Diabetes Disease Progression from Patient Records")
def H(t): doc.add_heading(t, 1)
def B(t): doc.add_paragraph(t, style="List Bullet")
def IMG(p, w=5.6): doc.add_picture(p, width=Inches(w))

H("1. Problem Statement")
doc.add_paragraph("Diabetes care depends on identifying which patients are likely to worsen. This project uses baseline "
                  "patient measurements to predict disease progression one year later, and identifies the factors "
                  "that matter most, so that high-risk patients can be flagged earlier.")
H("2. Dataset")
B(f"Source: Diabetes dataset (scikit-learn), {len(df)} patients, {X.shape[1]} baseline features.")
B("Features: age, sex, BMI, blood pressure, and six blood serum measurements (s1 to s6).")
B("Target: quantitative disease progression score after one year (higher means worse).")
B("Features in this dataset are mean-centred and scaled, so values show relative, not raw clinical, levels.")
B(f"Data quality: {missing} missing values and {dups} duplicate rows. No cleaning needed.")
H("3. Exploratory Analysis")
IMG("charts/01_target_distribution.png", 4.6)
doc.add_paragraph(f"Progression ranges from {y.min():.0f} to {y.max():.0f} with mean {y.mean():.0f} and median {y.median():.0f}; "
                  "the distribution is slightly right-skewed.")
IMG("charts/02_target_correlation.png", 4.8)
tc = tcorr.sort_values(ascending=False)
doc.add_paragraph(f"Strongest positive correlations with progression: {NAMES[tc.index[0]]} (r = {tc.iloc[0]:.2f}), "
                  f"{NAMES[tc.index[1]]} (r = {tc.iloc[1]:.2f}) and {NAMES[tc.index[2]]} (r = {tc.iloc[2]:.2f}). "
                  f"HDL shows the strongest negative relationship (r = {tcorr['s3']:.2f}).")
IMG("charts/04_top_factor_scatter.png", 6.3); IMG("charts/05_bmi_by_risk.png", 4.2)
IMG("charts/03_correlation_heatmap.png", 5.4)
doc.add_paragraph(f"Cholesterol measures are heavily intercorrelated (s1 and s2 r = {corr.loc['s1','s2']:.2f}), "
                  "so they overlap in information, which matters for linear models.")
H("4. Modelling")
doc.add_paragraph("Data was split 80/20 into training and test sets. Four regression models were trained and evaluated "
                  "on the held-out test set with R2, RMSE and MAE, plus 5-fold cross-validation.")
t = doc.add_table(rows=1, cols=5); t.style = "Light Grid Accent 1"
for i, h in enumerate(["Model", "R2", "RMSE", "MAE", "CV R2"]): t.rows[0].cells[i].text = h
for n, row in res.iterrows():
    c = t.add_row().cells; c[0].text = n
    for i, k in enumerate(["R2", "RMSE", "MAE", "CV R2 (5-fold)"]): c[i + 1].text = f"{row[k]:.3f}"
doc.add_paragraph(); IMG("charts/06_model_comparison.png", 4.4)
H("5. Best Model Evaluation")
doc.add_paragraph(f"{best} performed best with test R2 = {r['R2']:.2f}, RMSE = {r['RMSE']:.1f} and MAE = {r['MAE']:.1f}. "
                  "It explains a moderate share of the variance in progression, in line with the limited baseline data.")
IMG("charts/07_actual_vs_predicted.png", 6.2); IMG("charts/08_feature_importance.png", 4.8)
H("6. Key Findings and Conclusions")
for s in [f"Two factors dominate the predictions: {NAMES[topf[0]]} and {NAMES[topf[1]]}. All other features add comparatively little (next: {NAMES[topf[2]]}).",
          "Higher BMI and higher triglycerides are linked to worse progression; higher HDL is protective.",
          f"{best} gives the most reliable predictions (R2 = {r['R2']:.2f}); simple linear models perform close to complex ones, "
          "showing the relationships are mostly linear.",
          f"Average prediction error is about {r['MAE']:.0f} points on a {y.min():.0f} to {y.max():.0f} scale, so the model suits "
          "risk screening rather than exact clinical prediction."]:
    doc.add_paragraph(s, style="List Number")
H("7. Recommendations and Limitations")
B("Use the model to flag high-BMI, high-triglyceride, low-HDL patients for closer follow-up.")
B("Limitations: small sample (442), scaled features, no lifestyle or medication data, results not clinically validated.")
B("Future work: more patient data, feature engineering, hyperparameter tuning and external validation.")
doc.save("Healthcare_Report.docx")
print("best", best, r.to_dict(), "top", topf); print(tc.round(2).to_dict()); print(corr.loc['s1','s2'], y.median())
