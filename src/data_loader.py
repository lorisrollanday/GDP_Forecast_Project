# Import 
import pandas as pd
import re
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load and clean the data to trains our model and do visualization
def load_and_clean_data(gov_path, economic_path):
    # Read raw data
    gov_exp = pd.read_csv(gov_path)
    econ_data = pd.read_csv(economic_path)

    # Clean Government Expenditure data
    gov_exp["SERIES_CODE"] = gov_exp["SERIES_CODE"].apply(lambda x: str(x).split(".")[0]) # Get the country code
    gov_exp = gov_exp.drop(columns=["DATASET", "OBS_MEASURE", "COUNTRY"], errors='ignore') # Drop unnecessary columns
    
    # Clean Inflation/GDP/Unemployment data
    econ_data = econ_data.drop(columns=["Series Code", "Country Name"], errors='ignore') # Drop unnecessary columns
    
    # Standardize column years (e.g., "2000 [YR2000]" -> "2000") to have the same columns between these two datasets
    econ_data.rename(
        columns=lambda c: re.sub(r"\s*\[YR\d{4}\]", "", c) if re.match(r"\d{4}", c) else c, # Using regex to remove "[YRYYYY]"
        inplace=True
    )
    
    # Convert year columns in econ_data to numeric to ensure all values are numerical and usable for analysis and modeling
    year_cols = [col for col in econ_data.columns if re.match(r"^\d{4}$", str(col))] # Using regex to find year columns
    for col in year_cols:
        econ_data[col] = pd.to_numeric(econ_data[col], errors="coerce")

    # Standardize Indicator and Country Code names to both datasets have the same columns name for merging
    rename_map = {"SERIES_CODE": "Country Code", "Series Name": "Indicator", "INDICATOR": "Indicator"}
    gov_exp.rename(columns=rename_map, inplace=True)
    econ_data.rename(columns=rename_map, inplace=True)

    # Merge the two datasets
    df_merged = pd.concat([gov_exp, econ_data], ignore_index=True)
    # Melt the merged dataset (from one column per year to one column for Year and one column for Value)
    # We melt the data to reshape it into a format that is easier to analyze, merge, visualize, and model
    available_years = [c for c in df_merged.columns if re.match(r"^\d{4}$", str(c))]
    df_long = df_merged.melt(id_vars=["Country Code", "Indicator"], value_vars=available_years, var_name="Year", value_name="Value") # We melt the data
    df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce") # We ensure that all values are numerical
    df_long["Year"] = pd.to_numeric(df_long["Year"], errors="coerce") # We ensure that all values are numerical
    df_long = df_long.dropna(subset=["Value"]) # Drop rows with missing values
    
    # Pivot with the column Indicator so we can have one columns per indicator (before we had one columns for all the indicators and now we have one columns per indicator)
    df_final = df_long.pivot_table(index=["Country Code", "Year"], columns="Indicator", values="Value", aggfunc='mean').reset_index()
    
    # Create Lag features (at the year n we want to have the value of year n-1)
    df_final = df_final.sort_values(["Country Code", "Year"]) # Sort by country code and year so we can lag and take the value from the previous year
    cols_to_lag = [c for c in df_final.columns if c not in ["Country Code", "Year"]] # Get the four indicator columns and no country code and year
    for col in cols_to_lag:
        df_final[f"{col}_lag"] = df_final.groupby("Country Code")[col].shift(1) # Group by country code and shift by 1 year
    
    return df_final.dropna()

# Split the data for the training and the testing using the classical 80% for train, 20% for test
def split_data(df, target_col="GDP growth (annual %)", test_size=0.2, random_state=42):
    # Select only lagged features as predictors
    features = [c for c in df.columns if "_lag" in c]
    X = df[features]
    y = df[target_col]
    
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

# Create data visualizations for the correlation heatmap and country-specific plots
def create_data_visualizations(df_final, country_code="FRA", output_base="results/figures/data_visualization"):
    """Generates the correlation heatmap and country-specific plots using only df_final."""
    
    # Create the output directory
    os.makedirs(output_base, exist_ok=True)
    
    # --- 1. CORRELATION HEATMAP ---
    target_col = "GDP growth (annual %)"
    # Select only the target and the lagged (n-1 year indicator) columns for the heatmap
    lag_cols = [c for c in df_final.columns if "_lag" in c] + [target_col]
    
    if all(col in df_final.columns for col in lag_cols): # We check if all the columns are in the dataframe
        plt.figure(figsize=(10, 8))
        corr_matrix = df_final[lag_cols].corr() # Get the correlation matrix
        #rename to have a better readability
        rename_map = {
            "Expenditure, General government, Percent of GDP_lag": "Expenditure lag",
            "GDP growth (annual %)_lag": "GDP Growth lag",
            "Inflation, consumer prices (annual %)_lag": "Inflation lag",
            "Unemployment, total (% of total labor force) (modeled ILO estimate)_lag": "Unemployment lag",
            "GDP growth (annual %)": "GDP Growth",
            "Expenditure, General government, Percent of GDP": "Expenditure",
            "Inflation, consumer prices (annual %)": "Inflation",
            "Unemployment, total (% of total labor force) (modeled ILO estimate)": "Unemployment"
        }
        corr_matrix = corr_matrix.rename(columns=rename_map, index=rename_map)
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f", cbar_kws={'orientation': 'horizontal'}) # Plot the heatmap
        plt.title("Correlation: Indicators at n-1 vs GDP Growth at n")
        plt.tight_layout()
        plt.savefig(os.path.join(output_base, "correlation_heatmap.png"))
        plt.close()

    # --- 2. COUNTRY-SPECIFIC PLOTS ---
    # Filter for the chosen country
    df_country = df_final[df_final["Country Code"] == country_code].copy()
    
    # Identify the original indicators
    original_indicators = [
        c for c in df_final.columns 
        if "_lag" not in c and c not in ["Country Code", "Year"]
    ]

    for indicator in original_indicators: # One plot per indicator
        # Check if the column has data for this specific country
        if not df_country[indicator].dropna().empty:
            plt.figure(figsize=(10, 5))
            
            plt.scatter(df_country["Year"], df_country[indicator], s=80, color='royalblue', alpha=0.7) # s for size of points and alpha for transparency
            
            plt.title(f"{country_code} - {indicator} (Cleaned Data)")
            plt.xlabel("Year")
            plt.ylabel("Value")
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            
            # Clean filename to avoid forbiden characters
            clean_name = re.sub(r'[^\w\s-]', '', indicator).replace(' ', '_')
            plt.savefig(os.path.join(output_base, f"{country_code}_{clean_name}.png"))
            plt.close()