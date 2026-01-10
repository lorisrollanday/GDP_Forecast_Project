# Import
import os
from src.data_loader import (
    load_and_clean_data, 
    split_data, 
    create_data_visualizations,
)
from src.models import (
    train_random_forest,
    train_xgboost,
    train_linear_regression,
)
from src.evaluation import evaluate_and_save, xgb_feature_importance_save

# Paths to the raw data files
GOV_DATA = "data/raw/GovExp%.csv"
ECON_DATA = "data/raw/Infl-Gdp-unempl.csv"
# Country code for data visualization
COUNTRY_CODE = "CHE"

def main():
    # 1. Setup folders for results if they don't exist
    os.makedirs("results/figures", exist_ok=True)

    # 2. Data Loading and Splitting
    print("Pre-processing data...")
    df = load_and_clean_data(GOV_DATA, ECON_DATA)
    create_data_visualizations(df, country_code=COUNTRY_CODE)
    X_train, X_test, y_train, y_test = split_data(df)
    
    # 3. Train + Evaluate each model
    models = [
        ("RandomForest", train_random_forest(X_train, y_train)),
        ("XGBoost", train_xgboost(X_train, y_train)),
        ("LinearRegression", train_linear_regression(X_train, y_train)),
    ]

    print("Training & evaluating models...")
    for model_name, model in models:
        print(f"Generating results for {model_name}...")
        predictions = model.predict(X_test)
        evaluate_and_save(y_test, predictions, model_name, "results")
        if model_name == "XGBoost":
            xgb_feature_importance_save(model=model, model_name=model_name)

    # 4. Naive Baseline: Predict GDP(n) = GDP(n-1)
    print("Generating results for Naive Baseline...")
    y_pred_naive = X_test["GDP growth (annual %)_lag"]
    evaluate_and_save(y_test, y_pred_naive, "NaiveBaseline", "results")
    
    print("Done! Check the 'results/' folder for metrics and plots.")

if __name__ == "__main__":
    main()