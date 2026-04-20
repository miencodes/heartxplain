"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          XGBoost Heart Disease AI Agent — Medical-Grade Baseline             ║
║          Best Practice: Recall ≥ 0.80 | AUC-ROC optimized | SHAP explainer  ║
╚══════════════════════════════════════════════════════════════════════════════╝

Pipeline:
  1. Feature Engineering (clinical domain knowledge)
  2. Baseline XGBoost (default params)
  3. Optuna Bayesian Optimization (100 trials, 5-fold Stratified CV)
  4. Final model with best params + optimal threshold
  5. Full medical evaluation: Recall, Accuracy, AUC-ROC, F1, Specificity, PR-AUC, Brier
  6. SHAP global + per-patient explanations
  7. Save model (.pkl + .json) + metrics report
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import shap
import optuna
from optuna.samplers import TPESampler

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    recall_score, accuracy_score, roc_auc_score, f1_score,
    precision_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score,
    brier_score_loss
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH    = r"my_cardio_combined_cleaned.csv"
RESULTS_DIR  = "results"
RANDOM_STATE = 42
TEST_SIZE    = 0.20          # 80/20 split
N_TRIALS     = 100           # Optuna trials
CV_FOLDS     = 5             # Stratified K-Fold
RECALL_FLOOR = 0.80          # Medical hard constraint
TARGET_COL   = "cardio"

os.makedirs(RESULTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def print_section(title):
    print(f"\n{'═'*70}")
    print(f"  {title}")
    print(f"{'═'*70}")


def save_fig(fig, name):
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


def evaluate(y_true, y_pred, y_prob, label="Model"):
    """Return a dict with all medical metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)
    metrics = {
        "label":       label,
        "accuracy":    accuracy_score(y_true, y_pred),
        "recall":      recall_score(y_true, y_pred),          # sensitivity
        "precision":   precision_score(y_true, y_pred),
        "f1":          f1_score(y_true, y_pred),
        "specificity": specificity,
        "auc_roc":     roc_auc_score(y_true, y_prob),
        "pr_auc":      average_precision_score(y_true, y_prob),
        "brier":       brier_score_loss(y_true, y_prob),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn
    }
    return metrics


def print_metrics(m):
    print(f"\n  ┌─ {m['label']}")
    print(f"  │  Accuracy    : {m['accuracy']:.4f}")
    print(f"  │  Recall (Sen): {m['recall']:.4f}  ← sensitivity — must be ≥ 0.80")
    print(f"  │  Precision   : {m['precision']:.4f}")
    print(f"  │  F1-Score    : {m['f1']:.4f}")
    print(f"  │  Specificity : {m['specificity']:.4f}")
    print(f"  │  AUC-ROC     : {m['auc_roc']:.4f}")
    print(f"  │  PR-AUC      : {m['pr_auc']:.4f}")
    print(f"  │  Brier Score : {m['brier']:.4f}  (lower = better calibrated)")
    print(f"  └─ CM → TP={m['tp']}  TN={m['tn']}  FP={m['fp']}  FN={m['fn']}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print_section("1. LOADING DATA & FEATURE ENGINEERING")

df = pd.read_csv(DATA_PATH)
print(f"  Raw shape: {df.shape}")

# Drop non-predictor
df.drop(columns=["id"], inplace=True)

# ── Clinical derived features ──────────────────────────────────────────────
# Pulse Pressure: arterial stiffness indicator
df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]

# Mean Arterial Pressure: organ perfusion
df["map"] = df["ap_lo"] + (df["ap_hi"] - df["ap_lo"]) / 3.0

# BP ratio
df["bp_ratio"] = df["ap_hi"] / df["ap_lo"].replace(0, np.nan)
df["bp_ratio"].fillna(df["bp_ratio"].median(), inplace=True)

# Hypertension stage (JNC-7 thresholds)
def hypertension_stage(row):
    s, d = row["ap_hi"], row["ap_lo"]
    if s < 120 and d < 80:   return 0   # Normal
    elif s < 130:             return 1   # Elevated
    elif s < 140 or d < 90:  return 2   # Stage 1 HTN
    else:                     return 3   # Stage 2 HTN
df["htn_stage"] = df.apply(hypertension_stage, axis=1)

# Age-BMI interaction (aging + metabolic compounding)
df["age_bmi"] = df["age"] * df["bmi"]

# Cholesterol-Glucose interaction (metabolic syndrome)
df["chol_gluc"] = df["cholesterol"] * df["gluc"]

# BMI category (WHO)
def bmi_cat(b):
    if b < 18.5:   return 0  # Underweight
    elif b < 25.0: return 1  # Normal
    elif b < 30.0: return 2  # Overweight
    else:          return 3  # Obese
df["bmi_cat"] = df["bmi"].apply(bmi_cat)

print(f"  Engineered shape: {df.shape}")
print(f"  New features: pulse_pressure, map, bp_ratio, htn_stage, age_bmi, chol_gluc, bmi_cat")

# ── Split ──────────────────────────────────────────────────────────────────
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"  Class balance (train) — 0: {(y_train==0).sum()}  1: {(y_train==1).sum()}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. BASELINE XGBoost (default params)
# ─────────────────────────────────────────────────────────────────────────────
print_section("2. BASELINE XGBoost (Default Parameters)")

base_model = XGBClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    eval_metric="logloss",
    verbosity=0
)
base_model.fit(X_train, y_train)

base_prob  = base_model.predict_proba(X_test)[:, 1]
base_pred  = base_model.predict(X_test)
base_metrics = evaluate(y_test, base_pred, base_prob, "Baseline XGBoost")
print_metrics(base_metrics)


# ─────────────────────────────────────────────────────────────────────────────
# 3. OPTUNA HYPERPARAMETER OPTIMIZATION (or load existing)
# ─────────────────────────────────────────────────────────────────────────────
best_params_path = os.path.join(RESULTS_DIR, "best_params.json")

if os.path.exists(best_params_path):
    print_section("3. LOADING EXISTING BEST PARAMETERS")
    with open(best_params_path, "r") as f:
        best_params = json.load(f)
    print("  ✓ Loaded previously saved best params.")
else:
    print_section(f"3. OPTUNA OPTIMIZATION ({N_TRIALS} trials, {CV_FOLDS}-fold StratifiedKFold)")
    print(f"  Objective: maximize AUC-ROC  |  Hard constraint: Recall ≥ {RECALL_FLOOR}")
    print("  This may take 20-35 minutes on your hardware…")

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 1000),
            "max_depth":         trial.suggest_int("max_depth", 3, 9),
            "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
            "gamma":             trial.suggest_float("gamma", 0.0, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight":  trial.suggest_float("scale_pos_weight", 0.8, 1.5),
            "eval_metric": "logloss",
            "verbosity": 0,
            "random_state": RANDOM_STATE,
        }

        fold_aucs    = []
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

        mean_auc    = np.mean(fold_aucs)
        mean_recall = np.mean(fold_recalls)

        if mean_recall < RECALL_FLOOR:
            return mean_auc - 2.0 * (RECALL_FLOOR - mean_recall)

        return mean_auc

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    best_params = study.best_params
    with open(best_params_path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"\n  ✓ Saved → {best_params_path}")

best_params.update({"eval_metric": "logloss", "verbosity": 0, "random_state": RANDOM_STATE})


# ─────────────────────────────────────────────────────────────────────────────
# 4. FINAL MODEL TRAINING + OPTIMAL THRESHOLD
# ─────────────────────────────────────────────────────────────────────────────
print_section("4. FINAL MODEL TRAINING + OPTIMAL THRESHOLD")

final_model = XGBClassifier(**best_params)
final_model.fit(X_train, y_train)

final_prob = final_model.predict_proba(X_test)[:, 1]

# ── Find optimal threshold via F1 (with Recall ≥ 0.80 constraint) ──────────
precisions, recalls, thresholds = precision_recall_curve(y_test, final_prob)
f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)

# Only consider thresholds where recall >= floor
valid_mask = recalls[:-1] >= RECALL_FLOOR
if valid_mask.any():
    best_thresh_idx = np.argmax(f1_scores[:-1][valid_mask])
    candidate_thresholds = thresholds[valid_mask]
    optimal_threshold = candidate_thresholds[best_thresh_idx]
else:
    # Fallback: threshold that maximises recall if floor is too strict
    optimal_threshold = thresholds[np.argmax(recalls[:-1])]

print(f"  Optimal decision threshold: {optimal_threshold:.4f}  (default was 0.5000)")

final_pred = (final_prob >= optimal_threshold).astype(int)
final_metrics = evaluate(y_test, final_pred, final_prob, f"Tuned XGBoost (thresh={optimal_threshold:.3f})")
print_metrics(final_metrics)


# ─────────────────────────────────────────────────────────────────────────────
# 5. COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
print_section("5. BASELINE vs TUNED — COMPARISON")

comparison_rows = []
for m in [base_metrics, final_metrics]:
    comparison_rows.append({
        "Model":       m["label"],
        "Accuracy":    f"{m['accuracy']:.4f}",
        "Recall":      f"{m['recall']:.4f}",
        "Precision":   f"{m['precision']:.4f}",
        "F1":          f"{m['f1']:.4f}",
        "Specificity": f"{m['specificity']:.4f}",
        "AUC-ROC":     f"{m['auc_roc']:.4f}",
        "PR-AUC":      f"{m['pr_auc']:.4f}",
        "Brier":       f"{m['brier']:.4f}",
    })

comp_df = pd.DataFrame(comparison_rows)
print(comp_df.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print_section("6. GENERATING PLOTS")

PALETTE = {
    "bg":      "#0F1117",
    "card":    "#1A1D27",
    "accent1": "#E94560",
    "accent2": "#4ECDC4",
    "accent3": "#FFE66D",
    "text":    "#E8EAF0",
    "grid":    "#2A2D3A",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["card"],
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   PALETTE["text"],
    "xtick.color":       PALETTE["text"],
    "ytick.color":       PALETTE["text"],
    "text.color":        PALETTE["text"],
    "grid.color":        PALETTE["grid"],
    "legend.facecolor":  PALETTE["card"],
    "legend.edgecolor":  PALETTE["grid"],
    "font.family":       "DejaVu Sans",
})

# ── 6a. ROC Curves ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor(PALETTE["bg"])

for prob, m, color, lw in [
    (base_prob,  base_metrics,  PALETTE["accent2"], 1.5),
    (final_prob, final_metrics, PALETTE["accent1"], 2.5),
]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax.plot(fpr, tpr, color=color, linewidth=lw,
            label=f"{m['label']}  (AUC={m['auc_roc']:.4f})")

ax.plot([0,1],[0,1], "--", color=PALETTE["grid"], linewidth=1)
ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax.set_ylabel("True Positive Rate (Recall/Sensitivity)", fontsize=11)
ax.set_title("ROC Curve — Heart Disease Prediction", fontsize=14, fontweight="bold",
             color=PALETTE["accent1"])
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
save_fig(fig, "01_roc_curve.png")

# ── 6b. Precision-Recall Curves ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
for prob, m, color, lw in [
    (base_prob,  base_metrics,  PALETTE["accent2"], 1.5),
    (final_prob, final_metrics, PALETTE["accent1"], 2.5),
]:
    p, r, _ = precision_recall_curve(y_test, prob)
    ax.plot(r, p, color=color, linewidth=lw,
            label=f"{m['label']}  (PR-AUC={m['pr_auc']:.4f})")

ax.axhline(y=0.5, linestyle="--", color=PALETTE["grid"], linewidth=1, label="Random baseline")
ax.axvline(x=RECALL_FLOOR, linestyle=":", color=PALETTE["accent3"], linewidth=1.5,
           label=f"Recall floor ({RECALL_FLOOR})")
ax.set_xlabel("Recall (Sensitivity)", fontsize=11)
ax.set_ylabel("Precision", fontsize=11)
ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold", color=PALETTE["accent1"])
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
save_fig(fig, "02_pr_curve.png")

# ── 6c. Confusion Matrices (side by side) ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, m, title_clr in zip(axes, [base_metrics, final_metrics],
                             [PALETTE["accent2"], PALETTE["accent1"]]):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdYlGn",
        xticklabels=["Pred: No Disease", "Pred: Disease"],
        yticklabels=["True: No Disease", "True: Disease"],
        ax=ax, cbar=False, linewidths=0.5, linecolor=PALETTE["bg"],
        annot_kws={"size": 14, "weight": "bold"}
    )
    ax.set_title(m["label"], fontsize=11, fontweight="bold", color=title_clr)
    ax.set_ylabel("Actual", fontsize=10)
    ax.set_xlabel("Predicted", fontsize=10)

fig.suptitle("Confusion Matrices — Baseline vs Tuned", fontsize=14, fontweight="bold",
             color=PALETTE["accent1"], y=1.02)
save_fig(fig, "03_confusion_matrices.png")

# ── 6d. Metrics Bar Chart ────────────────────────────────────────────────────
metric_names = ["Accuracy", "Recall", "Precision", "F1", "Specificity", "AUC-ROC"]
base_vals  = [base_metrics["accuracy"],  base_metrics["recall"],  base_metrics["precision"],
              base_metrics["f1"],         base_metrics["specificity"], base_metrics["auc_roc"]]
final_vals = [final_metrics["accuracy"], final_metrics["recall"], final_metrics["precision"],
              final_metrics["f1"],        final_metrics["specificity"], final_metrics["auc_roc"]]

x  = np.arange(len(metric_names))
w  = 0.35
fig, ax = plt.subplots(figsize=(11, 6))
b1 = ax.bar(x - w/2, base_vals,  w, color=PALETTE["accent2"], alpha=0.85, label="Baseline")
b2 = ax.bar(x + w/2, final_vals, w, color=PALETTE["accent1"], alpha=0.85, label="Tuned")

for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8, color=PALETTE["text"])

ax.axhline(y=RECALL_FLOOR, linestyle="--", color=PALETTE["accent3"], linewidth=1.5,
           label=f"Recall floor {RECALL_FLOOR}")
ax.set_xticks(x)
ax.set_xticklabels(metric_names, fontsize=11)
ax.set_ylim(0.5, 1.02)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Baseline vs Tuned XGBoost — All Metrics", fontsize=14,
             fontweight="bold", color=PALETTE["accent1"])
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis="y")
save_fig(fig, "04_metrics_comparison.png")

# ── 6e. Optuna Optimization History ──────────────────────────────────────────
if os.path.exists(os.path.join(RESULTS_DIR, "05_optuna_analysis.png")):
    print("  Skipping Optuna history plot (loaded from saved params).")
else:
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        trial_nums = [t.number for t in study.trials]
        trial_vals = [t.value  for t in study.trials]
        best_so_far = np.maximum.accumulate([v if v is not None else 0 for v in trial_vals])

        axes[0].scatter(trial_nums, trial_vals, color=PALETTE["accent2"], alpha=0.4, s=20, label="Trial AUC")
        axes[0].plot(trial_nums, best_so_far, color=PALETTE["accent1"], linewidth=2, label="Best so far")
        axes[0].axhline(study.best_value, linestyle="--", color=PALETTE["accent3"],
                        linewidth=1, label=f"Best={study.best_value:.4f}")
        axes[0].set_xlabel("Trial")
        axes[0].set_ylabel("AUC-ROC (CV)")
        axes[0].set_title("Optuna Optimization History", fontweight="bold", color=PALETTE["accent1"])
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3)

        top_n  = max(1, len(study.trials) // 5)
        top_trials = sorted([t for t in study.trials if t.value is not None],
                            key=lambda t: t.value, reverse=True)[:top_n]
        param_vals = {}
        for t in top_trials:
            for k, v in t.params.items():
                param_vals.setdefault(k, []).append(v)

        param_ranges = {k: np.std(v) for k, v in param_vals.items()}
        sorted_params = sorted(param_ranges.items(), key=lambda x: x[1], reverse=True)[:10]
        pnames = [p[0] for p in sorted_params]
        pstds  = [p[1] for p in sorted_params]

        colors = [PALETTE["accent1"] if "rate" in n or "alpha" in n or "lambda" in n
                  else PALETTE["accent2"] for n in pnames]
        axes[1].barh(range(len(pnames)), pstds, color=colors, alpha=0.85)
        axes[1].set_yticks(range(len(pnames)))
        axes[1].set_yticklabels(pnames, fontsize=10)
        axes[1].set_xlabel("Std Dev in Top Trials")
        axes[1].set_title("Hyperparameter Variability\n(Top 20% Trials)", fontweight="bold",
                          color=PALETTE["accent1"])
        axes[1].grid(True, alpha=0.3, axis="x")

        fig.suptitle("Optuna Tuning Analysis", fontsize=14, fontweight="bold",
                     color=PALETTE["accent1"])
        save_fig(fig, "05_optuna_analysis.png")
    except NameError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# 7. SHAP EXPLANATIONS
# ─────────────────────────────────────────────────────────────────────────────
print_section("7. SHAP EXPLAINABILITY")

explainer  = shap.TreeExplainer(final_model)
# Use test set (capped at 2000 for speed)
sample_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_test), min(2000, len(X_test)), replace=False)
X_sample   = X_test.iloc[sample_idx]

print("  Computing SHAP values… (may take a minute)")
shap_values = explainer.shap_values(X_sample)

# ── 7a. SHAP Beeswarm (Global Summary) ──────────────────────────────────────
fig = plt.figure(figsize=(10, 7))
fig.patch.set_facecolor(PALETTE["bg"])
shap.summary_plot(shap_values, X_sample, show=False, plot_type="dot",
                  plot_size=None, color_bar=True)
plt.title("SHAP Global Feature Importance\n(Impact on Disease Prediction)",
          fontsize=14, fontweight="bold", color=PALETTE["accent1"], pad=12)
plt.tight_layout()
save_fig(fig, "06_shap_beeswarm.png")

# ── 7b. SHAP Bar Chart (Mean |SHAP|) ────────────────────────────────────────
mean_shap = np.abs(shap_values).mean(axis=0)
feat_names = X_sample.columns.tolist()
shap_df = pd.DataFrame({"feature": feat_names, "mean_shap": mean_shap})
shap_df = shap_df.sort_values("mean_shap", ascending=True)

fig, ax = plt.subplots(figsize=(9, 7))
colors_bar = [PALETTE["accent1"] if v > shap_df["mean_shap"].median()
              else PALETTE["accent2"] for v in shap_df["mean_shap"]]
ax.barh(shap_df["feature"], shap_df["mean_shap"], color=colors_bar, alpha=0.9)
ax.set_xlabel("Mean |SHAP Value|  (average contribution to prediction)", fontsize=11)
ax.set_title("Feature Importance via SHAP\n(Global — All Test Patients)",
             fontsize=14, fontweight="bold", color=PALETTE["accent1"])
ax.grid(True, alpha=0.3, axis="x")
save_fig(fig, "07_shap_importance_bar.png")

# ── 7c. SHAP Waterfall — single high-risk patient ────────────────────────────
high_risk_local_idx = np.argmax(final_prob[sample_idx])
patient_features = X_sample.iloc[[high_risk_local_idx]]
patient_shap = explainer(patient_features)

fig = plt.figure(figsize=(10, 6))
fig.patch.set_facecolor(PALETTE["bg"])
shap.plots.waterfall(patient_shap[0], show=False, max_display=15)
plt.title(f"SHAP Waterfall — Highest-Risk Patient\n(Predicted probability: {final_prob[sample_idx[high_risk_local_idx]]:.3f})",
          fontsize=13, fontweight="bold", color=PALETTE["accent1"])
plt.tight_layout()
save_fig(fig, "08_shap_waterfall_high_risk.png")

# ── 7d. SHAP Waterfall — low-risk patient ────────────────────────────────────
low_risk_local_idx = np.argmin(final_prob[sample_idx])
patient_lr = X_sample.iloc[[low_risk_local_idx]]
patient_shap_lr = explainer(patient_lr)

fig = plt.figure(figsize=(10, 6))
fig.patch.set_facecolor(PALETTE["bg"])
shap.plots.waterfall(patient_shap_lr[0], show=False, max_display=15)
plt.title(f"SHAP Waterfall — Lowest-Risk Patient\n(Predicted probability: {final_prob[sample_idx[low_risk_local_idx]]:.3f})",
          fontsize=13, fontweight="bold", color=PALETTE["accent1"])
plt.tight_layout()
save_fig(fig, "09_shap_waterfall_low_risk.png")


# ─────────────────────────────────────────────────────────────────────────────
# 8. XGBoost BUILT-IN FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
print_section("8. XGBOOST BUILT-IN FEATURE IMPORTANCE")

importances = final_model.feature_importances_
fi_df = pd.DataFrame({"feature": X_train.columns, "importance": importances})
fi_df = fi_df.sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 7))
colors_fi = [PALETTE["accent1"] if v > fi_df["importance"].median()
             else PALETTE["accent2"] for v in fi_df["importance"]]
ax.barh(fi_df["feature"], fi_df["importance"], color=colors_fi, alpha=0.9)
ax.set_xlabel("Feature Importance (Gain)", fontsize=11)
ax.set_title("XGBoost Built-in Feature Importance\n(Gain — Tuned Model)",
             fontsize=14, fontweight="bold", color=PALETTE["accent1"])
ax.grid(True, alpha=0.3, axis="x")
save_fig(fig, "10_xgb_feature_importance.png")


# ─────────────────────────────────────────────────────────────────────────────
# 9. SAVE MODEL
# ─────────────────────────────────────────────────────────────────────────────
print_section("9. SAVING MODEL")

joblib.dump(final_model, os.path.join(RESULTS_DIR, "xgb_best_model.pkl"))
final_model.save_model(os.path.join(RESULTS_DIR, "xgb_best_model.json"))
print(f"  ✓ Saved → {RESULTS_DIR}/xgb_best_model.pkl")
print(f"  ✓ Saved → {RESULTS_DIR}/xgb_best_model.json")

# Save threshold
with open(os.path.join(RESULTS_DIR, "optimal_threshold.json"), "w") as f:
    json.dump({"optimal_threshold": float(optimal_threshold),
               "recall_floor": RECALL_FLOOR}, f, indent=2)
print(f"  ✓ Saved → {RESULTS_DIR}/optimal_threshold.json")

# Save feature list (for inference)
with open(os.path.join(RESULTS_DIR, "feature_list.json"), "w") as f:
    json.dump(list(X_train.columns), f, indent=2)
print(f"  ✓ Saved → {RESULTS_DIR}/feature_list.json")


# ─────────────────────────────────────────────────────────────────────────────
# 10. FULL METRICS REPORT
# ─────────────────────────────────────────────────────────────────────────────
print_section("10. WRITING METRICS REPORT")

report_path = os.path.join(RESULTS_DIR, "metrics_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("=" * 70 + "\n")
    f.write("  XGBoost Heart Disease AI Agent — Full Metrics Report\n")
    f.write("=" * 70 + "\n\n")

    f.write(f"Dataset         : {DATA_PATH}\n")
    f.write(f"Rows            : {df.shape[0]}\n")
    f.write(f"Features (final): {X_train.shape[1]}\n")
    f.write(f"Train/Test split: {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}%\n")
    f.write(f"Optuna trials   : {N_TRIALS}\n")
    f.write(f"CV Folds        : {CV_FOLDS}\n")
    f.write(f"Recall floor    : {RECALL_FLOOR}\n")
    f.write(f"Optimal thresh  : {optimal_threshold:.4f}\n\n")

    for m in [base_metrics, final_metrics]:
        f.write("-" * 60 + "\n")
        f.write(f"  {m['label']}\n")
        f.write("-" * 60 + "\n")
        f.write(f"  Accuracy    : {m['accuracy']:.4f}\n")
        f.write(f"  Recall      : {m['recall']:.4f}\n")
        f.write(f"  Precision   : {m['precision']:.4f}\n")
        f.write(f"  F1-Score    : {m['f1']:.4f}\n")
        f.write(f"  Specificity : {m['specificity']:.4f}\n")
        f.write(f"  AUC-ROC     : {m['auc_roc']:.4f}\n")
        f.write(f"  PR-AUC      : {m['pr_auc']:.4f}\n")
        f.write(f"  Brier Score : {m['brier']:.4f}\n")
        f.write(f"  TP={m['tp']}  TN={m['tn']}  FP={m['fp']}  FN={m['fn']}\n\n")

    f.write("\n" + "=" * 70 + "\n")
    if 'study' in locals():
        f.write("  Best Hyperparameters (Optuna)\n")
        f.write("=" * 70 + "\n")
        for k, v in study.best_params.items():
            f.write(f"  {k:25s}: {v}\n")
    else:
        f.write("  Best Hyperparameters (Loaded)\n")
        f.write("=" * 70 + "\n")
        for k, v in best_params.items():
            f.write(f"  {k:25s}: {v}\n")

    f.write("\n" + "=" * 70 + "\n")
    f.write("  Classification Report — Tuned Model\n")
    f.write("=" * 70 + "\n")
    f.write(classification_report(y_test, final_pred,
                                   target_names=["No Disease", "Disease"]))

print(f"  ✓ Saved → {report_path}")


# ─────────────────────────────────────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "═" * 70)
print("  ✅  ALL DONE!")
print("═" * 70)
print(f"\n  Final Model — Key Metrics:")
print(f"    Accuracy    : {final_metrics['accuracy']:.4f}")
print(f"    Recall      : {final_metrics['recall']:.4f}")
print(f"    AUC-ROC     : {final_metrics['auc_roc']:.4f}")
print(f"    F1-Score    : {final_metrics['f1']:.4f}")
print(f"    Specificity : {final_metrics['specificity']:.4f}")
print(f"\n  Output files saved to → ./{RESULTS_DIR}/")
print("═" * 70)
