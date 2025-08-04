# House Price Predictor

This project is a machine learning-based solution to predict median house prices using the California housing dataset. It builds a full end-to-end pipeline including data preprocessing, transformation, model training, and inference.

## Project Overview

The model predicts housing prices based on features like location, income, number of rooms, population, and proximity to the ocean. It uses the Random Forest Regressor from scikit-learn, combined with robust data preprocessing steps such as:
- Handling missing values
- Feature scaling
- Categorical encoding

## Key Features

- Full preprocessing pipeline using `ColumnTransformer`
- Stratified sampling to maintain income distribution
- Random Forest model training and evaluation
- Saved pipeline and model using `joblib`
- Automatic inference pipeline using a test CSV (`input.csv`)
- Results exported to `output.csv`

## Files in This Repository

| File             | Description                                                  |
|------------------|--------------------------------------------------------------|
| `housepredictor.py` | Full data preprocessing and model training script          |
| `main.py`        | Unified script for training or inference depending on saved model |
| `housing.csv`    | Dataset used (expected to be present in the root directory)  |
| `pipeline.pkl`   | Serialized transformation pipeline (output after training)   |
| `model.pkl`      | Trained Random Forest model (output after training)          |
| `input.csv`      | Input test data for prediction (generated if missing)        |
| `output.csv`     | Predicted results with house values                          |

## How It Works

### 1. Training Phase
If `model.pkl` doesn't exist:
- Loads and preprocesses `housing.csv`
- Splits dataset using stratified sampling
- Trains Random Forest model
- Saves the model and preprocessing pipeline

### 2. Inference Phase
If `model.pkl` exists:
- Loads model and pipeline
- Reads test data from `input.csv`
- Applies transformations
- Makes predictions
- Saves results to `output.csv`

## Getting Started


