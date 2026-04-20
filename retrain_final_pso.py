import os, json
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import recall_score, roc_auc_score

from hpo_optimizers import PSO

DATA_PATH = "my_cardio_combined_cleaned.csv"
RESULTS_DIR = "results"
RECALL_FLOOR = 0.80

print('Loading Data & Features...')
df = pd.read_csv(DATA_PATH)
if "id" in df.columns: df.drop(columns=["id"], inplace=True)
df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
df["map"] = df["ap_lo"] + (df["ap_hi"] - df["ap_lo"]) / 3.0
df["bp_ratio"] = df["ap_hi"] / df["ap_lo"].replace(0, np.nan)
df["bp_ratio"].fillna(df["bp_ratio"].median(), inplace=True)
df["age_bmi"] = df["age"] * df["bmi"]
df["chol_gluc"] = df["cholesterol"] * df["gluc"]

X = df.drop(columns=["cardio"])
y = df["cardio"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

def map_params(vector):
    return {
        "n_estimators": int(100 + vector[0] * 900),
        "max_depth": int(3 + vector[1] * 6),
        "learning_rate": np.exp(np.log(0.005) + vector[2] * (np.log(0.3) - np.log(0.005))),
        "subsample": 0.5 + vector[3] * 0.5,
        "colsample_bytree": 0.5 + vector[4] * 0.5,
        "min_child_weight": int(1 + vector[5] * 9),
        "gamma": vector[6] * 1.0,
        "reg_alpha": np.exp(np.log(1e-8) + vector[7] * 20.72) if vector[7]>0 else 0,
        "reg_lambda": np.exp(np.log(1e-8) + vector[8] * 20.72) if vector[8]>0 else 0,
        "scale_pos_weight": 0.8 + vector[9] * 0.7,
        "eval_metric": "logloss",
        "verbosity": 0,
        "n_jobs": -1
    }

def evaluation_fitness(vector):
    params = map_params(vector)
    fold_aucs, fold_recalls = [], []
    for train_idx, val_idx in skf.split(X_train, y_train):
        clf = XGBClassifier(**params)
        clf.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        prob = clf.predict_proba(X_train.iloc[val_idx])[:, 1]
        pred = (prob >= 0.5).astype(int)
        fold_aucs.append(roc_auc_score(y_train.iloc[val_idx], prob))
        fold_recalls.append(recall_score(y_train.iloc[val_idx], pred))
    mean_auc = np.mean(fold_aucs)
    mean_recall = np.mean(fold_recalls)
    return mean_auc - 2.0 * (RECALL_FLOOR - mean_recall) if mean_recall < RECALL_FLOOR else mean_auc

print('Running PSO Optimization...')
pso = PSO(objective_function=evaluation_fitness, dim=10, population_size=10, iterations=5)
best_vec, _, _ = pso.optimize()
winning_params = map_params(best_vec)

with open('results/best_params_pso.json', 'w') as f:
    json.dump(winning_params, f, indent=2)

print('Training Final Model with PSO Parameters...')
final_xgb = XGBClassifier(**winning_params)
final_xgb.fit(X_train, y_train)

joblib.dump(final_xgb, os.path.join(RESULTS_DIR, 'xgb_best_model.pkl'))
final_xgb.save_model(os.path.join(RESULTS_DIR, 'xgb_best_model.json'))

print('PSO model override successful!')
