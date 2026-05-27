# ============================================================
#  Predictive Modeling - Titanic Survival Prediction
#  Dataset: titanic-dataset
#  Task: Binary Classification (Survived: 0 or 1)
# ============================================================

# ── 1. IMPORTS ───────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc
)


# ── 2. LOAD DATA ─────────────────────────────────────────────
df = pd.read_csv("data/Titanic-Dataset.csv")

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Shape: {df.shape}")
print(f"\nColumns:\n{df.columns.tolist()}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nData types:\n{df.dtypes}")

# ── 3. EXPLORATORY DATA ANALYSIS (EDA) ───────────────────────
print("\n" + "=" * 50)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)
print(f"\nSurvival rate: {df['Survived'].mean()*100:.1f}%")
print(f"\nSurvival by Sex:\n{df.groupby('Sex')['Survived'].mean()}")
print(f"\nSurvival by Pclass:\n{df.groupby('Pclass')['Survived'].mean()}")

# Plot EDA
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Titanic EDA", fontsize=16, fontweight='bold')

# Survival count
df['Survived'].value_counts().plot(kind='bar', ax=axes[0,0], color=['#E24B4A','#378ADD'])
axes[0,0].set_title("Survival Count")
axes[0,0].set_xticklabels(['Died', 'Survived'], rotation=0)

# Survival by Sex
df.groupby('Sex')['Survived'].mean().plot(kind='bar', ax=axes[0,1], color=['#534AB7','#1D9E75'])
axes[0,1].set_title("Survival Rate by Sex")
axes[0,1].set_ylabel("Survival Rate")
axes[0,1].set_xticklabels(['Female','Male'], rotation=0)

# Survival by Pclass
df.groupby('Pclass')['Survived'].mean().plot(kind='bar', ax=axes[0,2], color=['#EF9F27','#D85A30','#E24B4A'])
axes[0,2].set_title("Survival Rate by Pclass")
axes[0,2].set_ylabel("Survival Rate")
axes[0,2].set_xticklabels(['1st','2nd','3rd'], rotation=0)

# Age distribution
df['Age'].dropna().plot(kind='hist', bins=30, ax=axes[1,0], color='#85B7EB', edgecolor='white')
axes[1,0].set_title("Age Distribution")
axes[1,0].set_xlabel("Age")

# Age vs Survived (box)
df.boxplot(column='Age', by='Survived', ax=axes[1,1])
axes[1,1].set_title("Age by Survival")
axes[1,1].set_xlabel("Survived (0=No, 1=Yes)")
plt.sca(axes[1,1])
plt.title("Age by Survival")

# Fare distribution
df['Fare'].plot(kind='hist', bins=30, ax=axes[1,2], color='#5DCAA5', edgecolor='white')
axes[1,2].set_title("Fare Distribution")
axes[1,2].set_xlabel("Fare")

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150, bbox_inches='tight')
plt.show()
print("\nEDA plots saved to eda_plots.png")

# ── 4. DATA PREPROCESSING ────────────────────────────────────
print("\n" + "=" * 50)
print("DATA PREPROCESSING")
print("=" * 50)

df_clean = df.copy()

# Drop columns that won't help prediction
df_clean.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1, inplace=True)

# Fill missing Age with median
df_clean['Age'].fillna(df_clean['Age'].median(), inplace=True)

# Fill missing Embarked with mode
df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0], inplace=True)

# Encode categorical columns
le = LabelEncoder()
df_clean['Sex'] = le.fit_transform(df_clean['Sex'])           # male=1, female=0
df_clean['Embarked'] = le.fit_transform(df_clean['Embarked']) # C=0, Q=1, S=2

# Feature engineering: family size
df_clean['FamilySize'] = df_clean['SibSp'] + df_clean['Parch'] + 1
df_clean['IsAlone'] = (df_clean['FamilySize'] == 1).astype(int)

print(f"\nCleaned dataset shape: {df_clean.shape}")
print(f"Missing values after cleaning:\n{df_clean.isnull().sum()}")
print(f"\nFeatures used:\n{df_clean.columns.tolist()}")

# ── 5. FEATURE SELECTION & SPLIT ─────────────────────────────
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize', 'IsAlone']
X = df_clean[features]
y = df_clean['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ── 6. MODEL TRAINING ────────────────────────────────────────
print("\n" + "=" * 50)
print("MODEL TRAINING")
print("=" * 50)

models = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42)
}

results = {}
for name, model in models.items():
    # Use scaled data for LR, raw for tree-based
    X_tr = X_train_scaled if name == "Logistic Regression" else X_train
    X_te = X_test_scaled  if name == "Logistic Regression" else X_test

    model.fit(X_tr, y_train)
    preds = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]

    acc = accuracy_score(y_test, preds)
    cv  = cross_val_score(model, X_tr, y_train, cv=5, scoring='accuracy').mean()
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)

    results[name] = {
        'model': model, 'preds': preds, 'proba': proba,
        'accuracy': acc, 'cv_score': cv,
        'fpr': fpr, 'tpr': tpr, 'auc': roc_auc
    }

    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"{'─'*40}")
    print(f"  Test Accuracy  : {acc*100:.2f}%")
    print(f"  CV Accuracy    : {cv*100:.2f}%")
    print(f"  AUC-ROC        : {roc_auc:.4f}")
    print(f"\n{classification_report(y_test, preds, target_names=['Died','Survived'])}")

# ── 7. CONFUSION MATRICES ────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Confusion Matrices", fontsize=15, fontweight='bold')

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['preds'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Died','Survived'], yticklabels=['Died','Survived'])
    ax.set_title(f"{name}\nAcc: {res['accuracy']*100:.1f}%")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.show()
print("Confusion matrices saved to confusion_matrices.png")

# ── 8. ROC CURVES ────────────────────────────────────────────
plt.figure(figsize=(8, 6))
colors = ['#378ADD', '#1D9E75', '#D85A30']

for (name, res), color in zip(results.items(), colors):
    plt.plot(res['fpr'], res['tpr'], lw=2, color=color,
             label=f"{name} (AUC = {res['auc']:.3f})")

plt.plot([0,1],[0,1], 'k--', lw=1, label='Random classifier')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - All Models")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150, bbox_inches='tight')
plt.show()
print("ROC curves saved to roc_curves.png")

# ── 9. FEATURE IMPORTANCE (Random Forest) ───────────────────
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)

plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='#378ADD')
plt.title("Feature Importances - Random Forest")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches='tight')
plt.show()
print("Feature importance chart saved to feature_importance.png")

# ── 10. MODEL COMPARISON SUMMARY ────────────────────────────
print("\n" + "=" * 50)
print("MODEL COMPARISON SUMMARY")
print("=" * 50)
summary = pd.DataFrame({
    name: {
        'Test Accuracy': f"{res['accuracy']*100:.2f}%",
        'CV Accuracy':   f"{res['cv_score']*100:.2f}%",
        'AUC-ROC':       f"{res['auc']:.4f}"
    }
    for name, res in results.items()
}).T
print(summary.to_string())

best = max(results.items(), key=lambda x: x[1]['auc'])
print(f"\nBest model: {best[0]}  (AUC = {best[1]['auc']:.4f})")

# ── 11. PREDICT ON A NEW PASSENGER ──────────────────────────
print("\n" + "=" * 50)
print("SAMPLE PREDICTION (New Passenger)")
print("=" * 50)

# Example: 28-year-old female, 1st class, alone, paid £80, embarked at S
new_passenger = pd.DataFrame([{
    'Pclass': 1, 'Sex': 0, 'Age': 28, 'SibSp': 0,
    'Parch': 0, 'Fare': 80.0, 'Embarked': 2,
    'FamilySize': 1, 'IsAlone': 1
}])

for name, res in results.items():
    model = res['model']
    X_inp = scaler.transform(new_passenger) if name == "Logistic Regression" else new_passenger
    pred = model.predict(X_inp)[0]
    prob = model.predict_proba(X_inp)[0][1]
    print(f"  {name:<25} -> {'SURVIVED' if pred==1 else 'DIED'} (probability: {prob*100:.1f}%)")

print("\nProject complete! All charts saved as PNG files.")
