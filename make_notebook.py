import nbformat as nbf
import os
import json

nb = nbf.v4.new_notebook()

title_md = """# XGBoost Heart Disease AI Agent — Medical-Grade Baseline

This notebook walks through the data preparation, best-practice hyperparameter tuning (Optuna), and SHAP explainability for an XGBoost cardiovascular disease prediction model. 

Designed for medical reliability: the model is explicitly tuned to **maximize AUC-ROC** while strictly enforcing a **Recall (Sensitivity) floor of ≥ 0.80**.
"""

code1 = """import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (recall_score, accuracy_score, roc_auc_score, f1_score,
                             precision_score, confusion_matrix, precision_recall_curve,
                             roc_curve, classification_report)

import warnings
warnings.filterwarnings('ignore')

PALETTE = {'bg': '#0F1117', 'card': '#1A1D27', 'accent1': '#E94560', 
           'accent2': '#4ECDC4', 'accent3': '#FFE66D', 'text': '#E8EAF0', 'grid': '#2A2D3A'}

plt.rcParams.update({
    'figure.facecolor': PALETTE['bg'], 'axes.facecolor': PALETTE['card'],
    'axes.edgecolor': PALETTE['grid'], 'axes.labelcolor': PALETTE['text'],
    'xtick.color': PALETTE['text'], 'ytick.color': PALETTE['text'],
    'text.color': PALETTE['text'], 'grid.color': PALETTE['grid']
})
"""

data_md = """## 1. Load Data & Engineer Clinical Features
We add domain knowledge to give the tree models an edge."""

code2 = """df = pd.read_csv('my_cardio_combined_cleaned.csv')
if 'id' in df.columns:
    df.drop(columns=['id'], inplace=True)

# Engineer features
df['pulse_pressure'] = df['ap_hi'] - df['ap_lo']
df['map'] = df['ap_lo'] + (df['ap_hi'] - df['ap_lo']) / 3.0
df['bp_ratio'] = df['ap_hi'] / df['ap_lo'].replace(0, np.nan)
df['bp_ratio'].fillna(df['bp_ratio'].median(), inplace=True)
df['age_bmi'] = df['age'] * df['bmi']
df['chol_gluc'] = df['cholesterol'] * df['gluc']

# Split
X = df.drop(columns=['cardio'])
y = df['cardio']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
"""

eval_md = """## 2. Load Tuned Model
We load the Best Parameters previously found by Optuna and train our final model."""

code3 = """import json
with open('results/best_params.json', 'r') as f:
    best_params = json.load(f)
    
best_params.update({'eval_metric': 'logloss', 'verbosity': 0, 'random_state': 42})
print("Optimal Hyperparameters:")
for k, v in best_params.items(): print(f"  {k:20s}: {v}")

model = XGBClassifier(**best_params)
model.fit(X_train, y_train)
y_prob = model.predict_proba(X_test)[:, 1]
"""

thresh_md = """## 3. Apply Decision Threshold (Recall-Constrained)"""

code4 = """with open('results/optimal_threshold.json', 'r') as f:
    threshold_data = json.load(f)
    
optimal_threshold = threshold_data['optimal_threshold']
print(f"Applying threshold: {optimal_threshold:.4f}")

y_pred = (y_prob >= optimal_threshold).astype(int)

print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))

# Plot ROC
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color=PALETTE['accent1'], lw=2, label=f'AUC={roc_auc_score(y_test, y_prob):.4f}')
plt.plot([0,1],[0,1], '--', color=PALETTE['grid'])
plt.title('ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.legend()
plt.show()
"""

shap_md = """## 4. SHAP Explainability (Medical Trust)
Visualising the most critical features driving the predictions."""

code5 = """explainer = shap.TreeExplainer(model)
sample_idx = np.random.RandomState(42).choice(len(X_test), 2000, replace=False)
X_sample = X_test.iloc[sample_idx]
shap_values = explainer.shap_values(X_sample)

# Global Importance (Summary)
plt.figure(figsize=(9,6))
shap.summary_plot(shap_values, X_sample, show=False)
plt.title('SHAP Global Dependencies', color=PALETTE['accent1'], pad=20)
plt.show()
"""

cells = [
    nbf.v4.new_markdown_cell(title_md),
    nbf.v4.new_code_cell(code1),
    nbf.v4.new_markdown_cell(data_md),
    nbf.v4.new_code_cell(code2),
    nbf.v4.new_markdown_cell(eval_md),
    nbf.v4.new_code_cell(code3),
    nbf.v4.new_markdown_cell(thresh_md),
    nbf.v4.new_code_cell(code4),
    nbf.v4.new_markdown_cell(shap_md),
    nbf.v4.new_code_cell(code5)
]

nb.cells.extend(cells)
with open('XGBoost_Heart_Disease_Agent.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print('Notebook Generated.')
