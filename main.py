# ==========================================
# Imports
# ==========================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    classification_report,
)

sns.set_theme(style="whitegrid")


# ==========================================
# Part 1: Regression (Insurance Charges)
# ==========================================
ins = pd.read_csv("insurance.csv")
print("Shape:", ins.shape)
print(ins.head())
ins.info()
print(ins.describe())

# Cleaning
print(ins.isnull().sum())
print("Duplicates:", ins.duplicated().sum())
ins = ins.drop_duplicates().reset_index(drop=True)
print("Shape after cleaning:", ins.shape)

# EDA
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
sns.histplot(ins["charges"], kde=True, ax=ax[0, 0]).set_title("Distribution of charges")
sns.boxplot(data=ins, x="smoker", y="charges", ax=ax[0, 1]).set_title("Charges by smoker")
sns.scatterplot(data=ins, x="age", y="charges", hue="smoker", ax=ax[1, 0]).set_title("Age vs charges")
sns.scatterplot(data=ins, x="bmi", y="charges", hue="smoker", ax=ax[1, 1]).set_title("BMI vs charges")
plt.tight_layout()
plt.show()

sns.heatmap(ins.select_dtypes("number").corr(), annot=True, cmap="coolwarm")
plt.title("Correlation")
plt.show()


# Modeling function
def run_regression(data):
    X, y = data.drop(columns="charges"), data["charges"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes("number").columns.tolist()
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat),
    ])
    model = Pipeline([
        ("pre", pre),
        ("reg", LinearRegression()),
    ]).fit(Xtr, ytr)
    return model, Xtr, Xte, ytr, yte


ins2 = ins.copy()
ins2["smoker_bmi"] = ((ins2["smoker"] == "yes") & (ins2["bmi"] >= 30)).astype(int)

base = run_regression(ins)
improved = run_regression(ins2)

# Evaluation
rows = {}
for name, (m, Xtr, Xte, ytr, yte) in {"Baseline": base, "With smoker_bmi": improved}.items():
    p = m.predict(Xte)
    mse = mean_squared_error(yte, p)
    rows[name] = {
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAE": mean_absolute_error(yte, p),
        "R2 train": r2_score(ytr, m.predict(Xtr)),
        "R2 test": r2_score(yte, p),
        "R2 CV (5-fold)": cross_val_score(m, Xtr, ytr, cv=5, scoring="r2").mean(),
    }
print(pd.DataFrame(rows).T.round(3))

# Diagnostic plots & coefficients for improved model
m, Xtr, Xte, ytr, yte = improved
pred = m.predict(Xte)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(yte, pred, alpha=0.6)
ax[0].plot([yte.min(), yte.max()], [yte.min(), yte.max()], "r--")
ax[0].set(xlabel="Actual", ylabel="Predicted", title="Actual vs Predicted")

ax[1].scatter(pred, yte - pred, alpha=0.6)
ax[1].axhline(0, color="r", ls="--")
ax[1].set(xlabel="Predicted", ylabel="Residual", title="Residuals")
plt.show()

coef = pd.Series(
    m.named_steps["reg"].coef_,
    index=m.named_steps["pre"].get_feature_names_out(),
)
coef.sort_values().plot.barh(title="Coefficients")
plt.show()


# ==========================================
# Part 2: Classification (Telco Churn)
# ==========================================
tel = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Shape:", tel.shape)
print(tel.head())
tel.info()

# Cleaning
tel["TotalCharges"] = pd.to_numeric(tel["TotalCharges"], errors="coerce")
print("Missing TotalCharges:", tel["TotalCharges"].isnull().sum())
tel = tel.drop(columns="customerID").drop_duplicates().reset_index(drop=True)
tel["Churn"] = tel["Churn"].map({"No": 0, "Yes": 1})
print(tel["Churn"].value_counts(normalize=True).round(3))

# EDA
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
sns.countplot(data=tel, x="Churn", ax=ax[0, 0]).set_title("Class balance")
sns.barplot(data=tel, x="Contract", y="Churn", ax=ax[0, 1]).set_title("Churn rate by contract")
sns.histplot(data=tel, x="tenure", hue="Churn", multiple="stack", ax=ax[1, 0]).set_title("Tenure")
sns.boxplot(data=tel, x="Churn", y="MonthlyCharges", ax=ax[1, 1]).set_title("Monthly charges")
plt.tight_layout()
plt.show()

# Preprocessing & Modeling
X, y = tel.drop(columns="Churn"), tel["Churn"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

cat = X.select_dtypes(exclude="number").columns.tolist()
num = X.select_dtypes("number").columns.tolist()

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat),
])

models = {
    name: Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=2000, class_weight=w)),
    ]).fit(Xtr, ytr)
    for name, w in [("Normal", None), ("Balanced", "balanced")]
}

# Evaluation & Confusion Matrices
rows = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, (name, m) in enumerate(models.items()):
    p, prob = m.predict(Xte), m.predict_proba(Xte)[:, 1]
    rows[name] = {
        "Accuracy": accuracy_score(yte, p),
        "Precision": precision_score(yte, p),
        "Recall": recall_score(yte, p),
        "F1": f1_score(yte, p),
        "AUC": roc_auc_score(yte, prob),
        "F1 CV (5-fold)": cross_val_score(m, Xtr, ytr, cv=5, scoring="f1").mean(),
    }
    ConfusionMatrixDisplay(
        confusion_matrix(yte, p), display_labels=["Stay", "Churn"]
    ).plot(ax=ax[i], colorbar=False)
    ax[i].set_title(name)
    ax[i].grid(False)
plt.tight_layout()
plt.show()
print(pd.DataFrame(rows).T.round(3))

# ROC Curve
for name, m in models.items():
    prob = m.predict_proba(Xte)[:, 1]
    fpr, tpr, _ = roc_curve(yte, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(yte, prob):.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# Top 10 coefficients for Balanced model
m = models["Balanced"]
coef = pd.Series(
    m.named_steps["clf"].coef_[0],
    index=m.named_steps["pre"].get_feature_names_out(),
)
coef.sort_values(key=abs).tail(10).plot.barh(title="Top 10 coefficients")
plt.show()
