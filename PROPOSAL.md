Loris Rollanday (21303516) - Data Science and Advanced Programming 2025 (Simon
Scheidegger)


Prediction of Economic Performance — Machine Learning


Understanding which countries are likely to experience faster economic growth or rising inflation is a fundamental problem in economics and finance.
Governments use these forecasts to design policies, while investors rely on them to guide international portfolio allocation and risk management. In this project, I will focus specifically on predicting next-year GDP growth, using other macroeconomic indicators such as previous year GDP, inflation, interest rate and unemployment. I choose this indicator because it is the most widely used measure of a country’s economic performance, and changes in GDP often reflect underlying movements in inflation, unemployment, interest rates, and investment activity. For this reason, it is a natural and meaningful target variable: predicting GDP growth provides a concise summary of short-term economic prospects and is highly relevant for both policymakers and financial decision-making.


This topic is personally meaningful because I actively follow global markets
and manage my own small investment portfolio. Learning to apply machine learning to economic data will help me develop a structured and data-driven way of interpreting macroeconomic trends that influence investment decisions. This project offers a valuable opportunity to apply the techniques learned in class to a real-world question.


The dataset will combine annual macroeconomic indicators from public
sources such as the World Bank and OECD. Each observation will represent a
single country-year, including features like GDP growth, inflation, unemployment, and interest rates. With roughly 40 countries over 20 years, the dataset should contain about 800 observations, which is sufficient for model comparison.

After data cleaning and normalization using pandas and NumPy, I will build several predictive models:

Linear Regression, as a simple baseline.

Decision Tree, to capture non-linear relationships.

Random Forest and XGBoost, to improve predictive accuracy and identify
key features driving growth.


In addition, I will include naive baseline models, such as predicting next year’s value as equal to this year’s (“no change”) and using the historical average of past years.

Model performance will be evaluated through temporal validation. For
instance, models will be trained on data from 2000–2015 and tested on 2016–2023, ensuring predictions are made only on future data. Performance metrics will include RMSE and MAE for regression accuracy.


The main challenges will involve ensuring data consistency across countries,
managing missing observations, and avoiding overfitting with limited data. I will handle this through careful preprocessing, interpolation where necessary, and by comparing model performance against the naive baselines to ensure real
improvement. 

The project will be considered successful if the machine learning models outperform the naive and historical average baselines, provide interpretable results about which features influence economic growth, and demonstrate proper temporal validation methodology. The final analysis should reflect both technical accuracy and meaningful economic insight.