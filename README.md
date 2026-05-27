# 🚢 Titanic Survival Prediction

A beginner-to-intermediate machine learning project that predicts whether a Titanic passenger survived, using three classification algorithms and full evaluation metrics.

---

## 📁 Project Structure

```
titanic-ml-project/
│
├── titanic_ml_project.py       # Standalone Python script
├── titanic_ml_project.ipynb    # Jupyter Notebook version
├── Titanic-Dataset.csv         # Dataset (download from Kaggle)
├── requirements.txt            # Python dependencies
├── README.md                   # You are here
│
└── outputs/                    # Auto-generated when you run the project
    ├── eda_plots.png
    ├── confusion_matrices.png
    ├── roc_curves.png
    └── feature_importance.png
```

---

## 📦 Dataset

**Source:** [Kaggle — Titanic Dataset]


| Column | Description |
|---|---|
| `Survived` | Target — 0 = Died, 1 = Survived |
| `Pclass` | Ticket class (1st, 2nd, 3rd) |
| `Sex` | Passenger gender |
| `Age` | Passenger age |
| `SibSp` | Number of siblings/spouses aboard |
| `Parch` | Number of parents/children aboard |
| `Fare` | Ticket fare |
| `Embarked` | Port of embarkation (C, Q, S) |

---

## ⚙️ Installation

### 1. Clone or download this project

```bash
git clone https://github.com/your-username/titanic-ml-project.git
cd titanic-ml-project
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate       # macOS/Linux
venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Option A — Python Script

```bash
python titanic_ml_project.py
```

### Option B — Jupyter Notebook

```bash
jupyter notebook titanic_ml_project.ipynb
```

Or open `titanic_ml_project.ipynb` directly in **VS Code** (built-in notebook support).

---

## 🔬 Project Pipeline

```
Load Data → EDA → Preprocessing → Feature Engineering → Train/Test Split
    → Train Models → Evaluate → Visualize → Predict
```

| Step | Description |
|---|---|
| **EDA** | Survival rates by sex, class, age; correlation heatmap |
| **Preprocessing** | Fill missing Age/Embarked, encode categorical columns |
| **Feature Engineering** | Add `FamilySize` and `IsAlone` columns |
| **Models** | Logistic Regression · Decision Tree · Random Forest |
| **Evaluation** | Accuracy, 5-fold CV, AUC-ROC, Confusion Matrix, ROC Curve |
| **Prediction** | Predict survival for any custom passenger |

---

## 🤖 Models Used

| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear classifier; uses scaled features |
| Decision Tree | Interpretable tree-based model; `max_depth=5` |
| Random Forest | Ensemble of 100 trees; best overall performance |

---

## 📊 Sample Results

| Model | Test Accuracy | CV Accuracy | AUC-ROC |
|---|---|---|---|
| Logistic Regression | ~80% | ~80% | ~0.86 |
| Decision Tree | ~79% | ~80% | ~0.84 |
| Random Forest | ~82% | ~83% | ~0.88 |

> Results may vary slightly due to random seed differences.

---

## 📈 Output Charts

| File | Description |
|---|---|
| `eda_plots.png` | 6-panel EDA visualization |
| `confusion_matrices.png` | Side-by-side confusion matrices for all 3 models |
| `roc_curves.png` | Overlaid ROC curves with AUC scores |
| `feature_importance.png` | Random Forest feature importance bar chart |

---

## 🧪 Try Your Own Passenger

In the notebook (Cell 11) or at the bottom of the script, edit these values:

```python
new_passenger = pd.DataFrame([{
    'Pclass':   1,      # 1=First, 2=Second, 3=Third
    'Sex':      0,      # 0=Female, 1=Male
    'Age':      28,
    'SibSp':    0,
    'Parch':    0,
    'Fare':     80.0,
    'Embarked': 2,      # 0=Cherbourg, 1=Queenstown, 2=Southampton
    'FamilySize': 1,
    'IsAlone':  1
}])
```

---


## 🛠️ Requirements

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.1.0
```

---


