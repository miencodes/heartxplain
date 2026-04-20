import os
import shutil
import pandas as pd
import numpy as np
import joblib
import json

print("Moving model to backend...")
shutil.copy("../results/xgb_best_model.pkl", "heart_model_xgb.pkl")

print("Generating model columns...")
with open("../results/feature_list.json", "r") as f:
    feature_list = json.load(f)
joblib.dump(feature_list, "model_columns.pkl")

print("Generating representative background data for SHAP/LIME/Fairness...")
df = pd.read_csv("../my_cardio_combined_cleaned.csv")

if "id" in df.columns:
    df.drop(columns=["id"], inplace=True)

# Engineer features
df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
df["map"] = df["ap_lo"] + (df["ap_hi"] - df["ap_lo"]) / 3.0
df["bp_ratio"] = df["ap_hi"] / df["ap_lo"].replace(0, np.nan)
df["bp_ratio"] = df["bp_ratio"].fillna(df["bp_ratio"].median())

def htn_stage(row):
    s, d = row["ap_hi"], row["ap_lo"]
    if s < 120 and d < 80: return 0
    elif s < 130: return 1
    elif s < 140 or d < 90: return 2
    else: return 3
df["htn_stage"] = df.apply(htn_stage, axis=1)

df["age_bmi"] = df["age"] * df["bmi"]
df["chol_gluc"] = df["cholesterol"] * df["gluc"]

def bmi_cat(b):
    if b < 18.5: return 0
    elif b < 25.0: return 1
    elif b < 30.0: return 2
    else: return 3
df["bmi_cat"] = df["bmi"].apply(bmi_cat)

# Sample 50 rows for background to be extremely fast for API startup
background_df = df.sample(50, random_state=42)
background_df = background_df[feature_list] # ensure exact order and subset

background_df.to_csv("background_data.csv", index=False)
print("Background data saved!")
