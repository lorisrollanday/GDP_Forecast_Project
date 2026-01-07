# Economic Data Analysis Project

This project predicts GDP growth based on government expenditure, inflation, and unemployment using machine learning models.

## Setup instructions:

Create and activate a virtual environment, then install dependencies.
```
python -m venv venv
```

Activate the environment:

- macOS / Linux
    ```
    source venv/bin/activate
    ```
- Windows
    ```
    venv\Scripts\activate
    ```

Install the required packages:
```
pip install -r requirements.txt
```

## Usage:
Run the main execution script:
```
python main.py
```

## Results:
Data visualization and plots such as actual vs predicted graphs are saved in the results folder with also the performance metrics like MAE, MSE, R2.

## Economic Data Analysis & Prediction Project

This project automates the cleaning, processing, and predictive modeling of economic indicators (Government Expenditure, Inflation, Unemployment) to forecast GDP Growth using a Random Forest Regressor, XGBoost and Multiple linear regression.

## Project Architecture
```
project/
├── data/
│   └── raw/                     # Dataset
│       ├── GovExp%.csv          # Expenditure data
│       └── Infl-Gdp-unempl.csv  # Inflation, GDP and unemployment data 
├── notebooks/
│   └── EDA.ipynb                # Sand bath
├── results/                     # Generated output
│   ├── figures/                 # Performance plots and Data visualization
│   └── metrics.json             # Metrics of the different models
├── src/                         # Source code modules
│   ├── __init__.py              # Makes src a Python package
│   ├── data_loader.py           # Data cleaning, Data visualization and Train/Test splitting
│   ├── models.py                # Model training logic
│   └── evaluation.py            # Metrics calculation and plotting
├── .gitignore                   # ignored and not tracked files
├── main.py                      # Orchestration script
├── requirements.txt             # Project dependencies
├── PROPOSAL.md                  # Proposal of the project
└── README.md                    # Project documentation
```
## Result
The XGBoost is the best.<br>
- Linear Regression 
```
    "MAE": 2.4990063846702832,
    "MSE": 14.219226575220379,
    "R2": 0.18347786628544083
```
- Naive Baseline
```
    "MAE": 2.815473035618104,
    "MSE": 19.730969184718994,
    "R2": -0.13302738188580232
```
- Random Forest
```
    "MAE": 2.264258382639791,
    "MSE": 12.505677091168563,
    "R2": 0.2818764024886511
```
- XGBoost
```
    "MAE": 2.2767537410691565,
    "MSE": 12.333005333920601,
    "R2": 0.2917918722868502
```