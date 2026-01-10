# Import
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os

# Function to evaluate our model based on MAE, MSE and R2 and save the results
def evaluate_and_save(y_true, y_pred, model_name, output_dir):
    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }
    
    # Save metrics on a json file to store the results
    with open(os.path.join(output_dir, f"{model_name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    
    # Actual vs Predicted value to visualize the performance of the model
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5) # Plot the point 
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], '--r') # Plot the line
    plt.title(f"{model_name}: Actual vs Predicted")
    plt.xlabel("Actual GDP Growth")
    plt.ylabel("Predicted GDP Growth")
    plt.savefig(os.path.join(output_dir, "figures", f"{model_name}_results.png"))
    plt.close()
    
    return metrics

# Function to save XGBoost feature to analyze feature importance
def xgb_feature_importance_save(model, model_name, output_dir="results"):
    booster = model.get_booster() # Get booster to have access to feature importance
    importance = booster.get_score(importance_type='gain')

    # Save importance to JSON
    with open(os.path.join(output_dir, f"{model_name}_feature_importance.json"), "w") as f:
        json.dump(importance, f, indent=4)

    # Bar plot
    if importance: # If importance is not empty
        features = list(importance.keys()) # Get features
        rename_map = {
            "Expenditure, General government, Percent of GDP_lag": "Expenditure lag",
            "GDP growth (annual %)_lag": "GDP Growth lag",
            "Inflation, consumer prices (annual %)_lag": "Inflation lag",
            "Unemployment, total (% of total labor force) (modeled ILO estimate)_lag": "Unemployment lag"
        }
        features = [rename_map.get(f, f) for f in features]
        gains = list(importance.values()) # Get gains

        plt.figure(figsize=(10, 6))
        plt.barh(features, gains) # Plot the bar horizontal
        plt.xlabel("Gain")
        plt.title(f"{model_name} Feature Importance (Gain)")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "figures", f"{model_name}_feature_importance.png"))
        plt.close()

    return importance
