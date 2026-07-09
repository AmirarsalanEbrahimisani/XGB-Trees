# Car Fuel Efficiency Prediction using Tree-Based Ensembles

## Overview
This repository contains a machine learning project focused on predicting vehicle fuel efficiency (`fuel_efficiency_mpg`) using tree-based regression models. The project explores Decision Trees, Random Forests, and XGBoost algorithms, highlighting hyperparameter tuning and feature importance analysis.

## Dataset
The model is trained on the `car_fuel_efficiency.csv` dataset. 
Features include:
*   `engine_displacement`, `num_cylinders`, `horsepower`, `vehicle_weight`, `acceleration`, `model_year`.
*   Categorical attributes: `origin`, `fuel_type`, `drivetrain`, `num_doors`.
*   Target Variable: `fuel_efficiency_mpg`.

## Data Preprocessing
*   **Missing Values:** Handled by filling NAs with zeros.
*   **Data Splitting:** The dataset was split into Training (60%), Validation (20%), and Test (20%) sets using `random_state=1`.
*   **Feature Encoding:** Applied `DictVectorizer(sparse=True)` to transform the dataframes into matrices and one-hot encode categorical variables.

## Modeling & Evaluation
The primary evaluation metric used throughout the project is the Root Mean Squared Error (RMSE).

1.  **Decision Tree Regressor:** Trained a baseline decision tree with `max_depth=1` to observe the primary splitting feature.
2.  **Random Forest Regressor:** 
    *   Trained an ensemble model and evaluated the validation RMSE.
    *   Performed hyperparameter tuning over `n_estimators` (from 10 to 200) and `max_depth` (10, 15, 20, 25) to optimize model performance, bringing the RMSE down to approximately 0.44.
    *   Extracted `feature_importances_` to identify the most critical physical characteristics influencing fuel efficiency.
3.  **XGBoost Regressor:** 
    *   Trained a gradient boosting model using the `XGBRegressor` API.
    *   Experimented with the learning rate (`eta`) to compare model convergence and RMSE on the validation set.

## Requirements
*   Python 3.x
*   NumPy & Pandas
*   Matplotlib & Seaborn
*   Scikit-Learn
*   XGBoost
