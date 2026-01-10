# Import libraries
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression

#Creations of functions to train the 4 models

# Function to train the Random Forest model
def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    """
    Creates and fits a Random Forest Regressor.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators, # Number of tree it will construct
        random_state=random_state # For reproducibility
    )
    model.fit(X_train, y_train) # Train part 
    return model

# Function to train the Multiple Linear Regression
def train_linear_regression(X_train, y_train):
    """
    Creates and fits a Multiple Linear Regression model.
    """
    model = LinearRegression()
    model.fit(X_train, y_train) # Train part 
    return model

from xgboost import XGBRegressor

# Function to train XGBoost
def train_xgboost(
    X_train,
    y_train,
    n_estimators=100, 
    max_depth=4,
    random_state=42
):
    """
    Creates and fits an XGBoost Regressor.
    """
    model = XGBRegressor(
        n_estimators=n_estimators, # Number of tree it will construct
        max_depth=max_depth, # Depth of the tree
        objective="reg:squarederror", # Loss function to optimize the XGBoost
        random_state=random_state # For reproducibility
    )
    model.fit(X_train, y_train) # Train part 
    return model
