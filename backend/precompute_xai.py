import pandas as pd
import numpy as np
import joblib
import shap
import json
import os

def precompute():
    print("Starting XAI Pre-computation for Vercel Deployment...")
    
    # Paths
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(backend_dir, 'heart_model_xgb.json')
    columns_path = os.path.join(backend_dir, 'model_columns.pkl')
    data_path = os.path.join(backend_dir, 'background_data.csv')
    output_path = os.path.join(backend_dir, 'shap_summary.json')

    try:
        # 1. Load Model
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(model_path)
        print("Model loaded.")

        # 2. Load Columns
        model_columns = joblib.load(columns_path)
        print("Columns loaded.")

        # 3. Load Background Data
        background_df = pd.read_csv(data_path)
        background_df = background_df[model_columns]
        print(f"Background data loaded ({len(background_df)} samples).")

        # 4. Initialize SHAP
        explainer_shap = shap.TreeExplainer(model)
        print("SHAP Explainer initialized.")

        # 5. Compute Values
        print("Computing SHAP values (Beeswarm data)...")
        shap_values_all = explainer_shap.shap_values(background_df)
        
        # Handle XGBoost 2.0+ class indexing
        if isinstance(shap_values_all, list):
            shap_values_all = shap_values_all[1]
        
        summary_data = {
            "feature_names": list(model_columns),
            "shap_values": shap_values_all.tolist(),
            "feature_values": background_df.values.tolist(),
            "n_samples": len(background_df)
        }

        # 6. Save to JSON
        with open(output_path, 'w') as f:
            json.dump(summary_data, f)
        
        print(f"Successfully saved pre-computed XAI data to: {output_path}")

    except Exception as e:
        print(f"Error during pre-computation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    precompute()
