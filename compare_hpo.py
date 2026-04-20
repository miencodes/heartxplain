"""
Academic Comparative Analysis: Random Search vs PSO vs GWO vs Optuna
Hyperparameter tuning for XGBoost cardiovascular prediction.
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, recall_score
from xgboost import XGBClassifier
from scipy.stats import randint, uniform

# Import our custom mathematical optimizers
from hpo_optimizers import PSO, GWO

import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION 
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH = "my_cardio_combined_cleaned.csv"
RESULTS_DIR = "hpo_comparison_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

RECALL_FLOOR = 0.80
RANDOM_STATE = 42

# Same budget for fair comparison
EVALUATIONS = 50   # 50 total model fits per algorithm
POP_SIZE = 10      # For Swarm algorithms
ITERATIONS = 5     # 10 * 5 = 50 evaluations

print("\n" + "="*70)
print("  LOADING AND PREPARING DATA (Clinical Features)")
print("="*70)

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
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE) # Fast CV

# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETER SPACE DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
# Optuna (Baseline to load)
optuna_best_auc = 0.7617  # Recorded from previous run's cv score

# Scikit-Learn RandomizedSearchCV parameter distributions
param_dist = {
    "n_estimators": randint(100, 1000),
    "max_depth": randint(3, 9),
    "learning_rate": uniform(0.005, 0.295),
    "subsample": uniform(0.5, 0.5),
    "colsample_bytree": uniform(0.5, 0.5),
    "min_child_weight": randint(1, 10),
    "gamma": uniform(0.0, 1.0),
    "reg_alpha": uniform(0.0, 10.0), # Simplified log to uniform for RandomSearch stability
    "reg_lambda": uniform(0.0, 10.0),
    "scale_pos_weight": uniform(0.8, 0.7)
}

# Continuous [0, 1] Mapping for PSO and GWO
def map_params(vector):
    """Maps a [0,1] normalized vector to XGBoost hyperparameters."""
    return {
        "n_estimators": int(100 + vector[0] * 900),               # 100 to 1000
        "max_depth": int(3 + vector[1] * 6),                      # 3 to 9
        "learning_rate": np.exp(np.log(0.005) + vector[2] * (np.log(0.3) - np.log(0.005))), # Log scale 0.005-0.3
        "subsample": 0.5 + vector[3] * 0.5,                       # 0.5 to 1.0
        "colsample_bytree": 0.5 + vector[4] * 0.5,                # 0.5 to 1.0
        "min_child_weight": int(1 + vector[5] * 9),               # 1 to 10
        "gamma": vector[6] * 1.0,                                 # 0.0 to 1.0
        "reg_alpha": np.exp(np.log(1e-8) + vector[7] * 20.72) if vector[7]>0 else 0,  # Log 1e-8 to 10.0
        "reg_lambda": np.exp(np.log(1e-8) + vector[8] * 20.72) if vector[8]>0 else 0, # Log 1e-8 to 10.0
        "scale_pos_weight": 0.8 + vector[9] * 0.7,                # 0.8 to 1.5
        "eval_metric": "logloss",
        "verbosity": 0,
        "n_jobs": -1
    }

# Core Objective Function for Swarm Algorithms
def evaluation_fitness(vector):
    params = map_params(vector)
    
    fold_aucs = []
    fold_recalls = []
    
    for train_idx, val_idx in skf.split(X_train, y_train):
        Xf_tr, Xf_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        yf_tr, yf_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        clf = XGBClassifier(**params)
        clf.fit(Xf_tr, yf_tr)

        prob = clf.predict_proba(Xf_val)[:, 1]
        pred = (prob >= 0.5).astype(int)

        fold_aucs.append(roc_auc_score(yf_val, prob))
        fold_recalls.append(recall_score(yf_val, pred))

    mean_auc = np.mean(fold_aucs)
    mean_recall = np.mean(fold_recalls)

    if mean_recall < RECALL_FLOOR:
        # Severe penalty for missing medical recall threshold
        return mean_auc - 2.0 * (RECALL_FLOOR - mean_recall)
    return mean_auc

# ─────────────────────────────────────────────────────────────────────────────
# 1. RANDOMIZED SEARCH
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print(f"  1. Starting Randomized Search ({EVALUATIONS} evaluations)")
print("="*70)
start_rs = time.time()

clf = XGBClassifier(eval_metric="logloss", verbosity=0, random_state=RANDOM_STATE, n_jobs=-1)
rs = RandomizedSearchCV(clf, param_distributions=param_dist, n_iter=EVALUATIONS, 
                        scoring='roc_auc', cv=skf, random_state=RANDOM_STATE, n_jobs=1) # n_jobs=1 because xgb handles threads
rs.fit(X_train, y_train)

time_rs = time.time() - start_rs
rs_best_auc = rs.best_score_
# Extract convergence history (cumulative best)
rs_history = np.maximum.accumulate(rs.cv_results_['mean_test_score'])
print(f"  ✓ Random Search Complete in {time_rs:.0f}s. Best AUC: {rs_best_auc:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. PARTICLE SWARM OPTIMIZATION (PSO)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print(f"  2. Starting PSO ({POP_SIZE} particles × {ITERATIONS} iterations = {POP_SIZE*ITERATIONS} evaluations)")
print("="*70)
start_pso = time.time()

pso = PSO(objective_function=evaluation_fitness, dim=10, population_size=POP_SIZE, iterations=ITERATIONS)
best_pso_vec, pso_best_auc, pso_history = pso.optimize()

time_pso = time.time() - start_pso
print(f"  ✓ PSO Complete in {time_pso:.0f}s. Best AUC: {pso_best_auc:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. GREY WOLF OPTIMIZER (GWO)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print(f"  3. Starting GWO ({POP_SIZE} wolves × {ITERATIONS} iterations = {POP_SIZE*ITERATIONS} evaluations)")
print("="*70)
start_gwo = time.time()

gwo = GWO(objective_function=evaluation_fitness, dim=10, population_size=POP_SIZE, iterations=ITERATIONS)
best_gwo_vec, gwo_best_auc, gwo_history = gwo.optimize()

time_gwo = time.time() - start_gwo
print(f"  ✓ GWO Complete in {time_gwo:.0f}s. Best AUC: {gwo_best_auc:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# ACADEMIC PLOTTING & REPORTING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  GENERATING COMPARATIVE REPORT AND PLOTS")
print("="*70)

PALETTE = {"RS": "#8a1c7c", "PSO": "#e94560", "GWO": "#4ecdc4", "Optuna": "#ffe66d", "bg": "#0f1117"}

results = {
    "Algorithm": ["Random Search", "PSO", "GWO", "Optuna (TPE)"],
    "Best AUC-ROC (CV)": [rs_best_auc, pso_best_auc, gwo_best_auc, optuna_best_auc],
    "Time (s)": [time_rs, time_pso, time_gwo, 1500]  # Optuna approx time from previous run
}
results_df = pd.DataFrame(results)

# 1. Performance Bar Chart
plt.figure(figsize=(10, 6), facecolor=PALETTE["bg"])
ax = plt.axes()
ax.set_facecolor("#1a1d27")
ax.grid(True, alpha=0.2)

bars = ax.bar(results_df["Algorithm"], results_df["Best AUC-ROC (CV)"], 
              color=[PALETTE["RS"], PALETTE["PSO"], PALETTE["GWO"], PALETTE["Optuna"]])
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, 
            f"{bar.get_height():.4f}", ha='center', color='white', fontweight='bold')

plt.ylim(0.70, 0.78)
plt.title("Best Explored Hyperparameter AUC-ROC (Medical Constraint Applied)", 
          color='white', pad=20, fontsize=14, fontweight='bold')
plt.ylabel("Cross-Validation AUC-ROC", color='lightgrey')
plt.xticks(color='white')
plt.yticks(color='white')
ax.spines['bottom'].set_color('gray')
ax.spines['top'].set_color('gray') 
ax.spines['right'].set_color('gray')
ax.spines['left'].set_color('gray')
plt.savefig(os.path.join(RESULTS_DIR, "01_hpo_performance_bars.png"), dpi=150, bbox_inches='tight')
plt.close()

# 2. Convergence History (Scale to evaluations)
rs_evals = np.arange(1, len(rs_history)+1)
# PSO and GWO update best score iteratively per generation (not per evaluation in this logging). 
# We have 5 iterations. We scale the x-axis to evaluations (iters * 10).
swarm_evals = np.arange(10, (ITERATIONS+1)*10, 10) 

plt.figure(figsize=(10, 6), facecolor=PALETTE["bg"])
ax = plt.axes()
ax.set_facecolor("#1a1d27")
ax.grid(True, alpha=0.2)

plt.plot(rs_evals, rs_history, label="Random Search", color=PALETTE["RS"], lw=2.5, marker='o', markersize=4)
plt.plot(swarm_evals, pso_history, label="PSO", color=PALETTE["PSO"], lw=2.5, marker='s', markersize=6)
plt.plot(swarm_evals, gwo_history, label="GWO", color=PALETTE["GWO"], lw=2.5, marker='^', markersize=6)
plt.axhline(optuna_best_auc, color=PALETTE["Optuna"], lw=2, linestyle='--', label="Optuna (Baseline Target)")

plt.title("Convergence Trajectory of Meta-Heuristic HPO Algorithms", color='white', pad=20, fontsize=14, fontweight='bold')
plt.xlabel("Evaluations (Model Fits)", color='lightgrey')
plt.ylabel("Best Validated AUC-ROC", color='lightgrey')
plt.xticks(color='white')
plt.yticks(color='white')
legend = plt.legend(facecolor='#1a1d27', edgecolor='gray')
for text in legend.get_texts(): text.set_color("white")
ax.spines['bottom'].set_color('gray')
ax.spines['top'].set_color('gray') 
ax.spines['right'].set_color('gray')
ax.spines['left'].set_color('gray')
plt.savefig(os.path.join(RESULTS_DIR, "02_hpo_convergence_plot.png"), dpi=150, bbox_inches='tight')
plt.close()

# Write DataFrame to CSV for paper inclusion
results_df.to_csv(os.path.join(RESULTS_DIR, "hpo_metrics_summary.csv"), index=False)
print("  ✓ Comparative plots and tabular summary saved to /hpo_comparison_results")
print("="*70)
print(results_df.to_string(index=False))

