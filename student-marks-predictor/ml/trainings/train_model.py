import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)

# =====================================================================
# Project Path
# =====================================================================

CURRENT_FILE = Path(__file__).resolve()
PROJECT_DIR = CURRENT_FILE.parents[3]

DATA_PATH = (PROJECT_DIR / "student-marks-predictor" / "data" / "processed" / 'df.csv')
MODEL_DIR = ( PROJECT_DIR/ 'student-marks-predictor' / 'ml' / 'models')

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "student_marks_predictor.joblib"

METRICS_PATH = MODEL_DIR / "model_metrics.json"

# =====================================================================
# FEATURE AND TARGET DEFINATION
# =====================================================================

FEATURES = ["Hours Studied", "Previous Scores", "Extracurricular Activities", "Sleep Hours", "Sample Question Papers Practiced"]
TARGET = "Performance Index"



# =====================================================================
# LOAD DATASET
# =====================================================================

def load_data():
    df = pd.read_csv(DATA_PATH)
    print("\nDataset loaded successfully!")
    print("Dataset Shape:",df.shape)
    return df

# =====================================================================
# DATA VALIDATION
# =====================================================================

def validate_data(df):
    required_columns = FEATURES + [TARGET]
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")
    
    if df.duplicated().any():
        raise ValueError("Dataset contains duplicate records.")

    if not set(
        df["Extracurricular Activities"].unique()).issubset({"Yes","No"}):
        raise ValueError("Unexpected extracurricula activity values.")
    
    print("\nData Validation successful!")
    

# ======================================================================
# PREPROCESSING PIPELINE
# ======================================================================

def preprocessing_pipeline():
    numerical_features = ["Hours Studied", "Previous Scores", "Sleep Hours","Sample Question Papers Practiced"]
    categorical_features = ["Extracurricular Activities"]
    
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')
    
    preprocessor = ColumnTransformer(
        transformers = [
            ("num", numerical_transformer, numerical_features), 
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    
    pipeline = Pipeline(steps = [
        ("preprocessor",preprocessor),
        ("model", LinearRegression())
    ])
    
    return pipeline


# ====================================================================
# MODEL TRAINING AND EVALUATION
# ====================================================================

def train_and_evaluate(df):
    X = df[FEATURES]
    y= df[TARGET]
    
    X_train, X_test, y_train, y_test = (train_test_split(X,y,test_size=0.2,random_state=42))
    
    pipeline = preprocessing_pipeline()
    
    # Train model on only training data
    pipeline.fit(X_train, y_train)
    
    # Test prediction 
    predictions = pipeline.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)
    
    metrics = {
        "Algorithm": "Linear Regression",
        "Training Samples": len(X_train),
        "Testing Samples": len(X_test),
        "Mean Absolute Error": round(mae, 5),
        "Mean Squared Error": round(mse, 5),
        "Root Mean Squared Error": round(rmse, 5),
        "R2-Score": round(r2, 5)
    }
    
    print("\n============= MODEL EVALUATION =============")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    
    return metrics

# ===================================================================
# FINAL PRODUCTION MODEL 
# ===================================================================

def save_production_model(df):
    X = df[FEATURES]
    y = df[TARGET]
    
    production_pipeline = preprocessing_pipeline()
    
    # Retrain on complete dataset 
    production_pipeline.fit(X,y)
    
    # Save Model
    joblib.dump(
        production_pipeline,
        MODEL_PATH
    )
    
    print("\nProduction Model Saved!")
    print("Model Location:", MODEL_PATH)
    
    return production_pipeline

# ======================================================================
# SAVE MODEL METRICS
# ======================================================================

def save_metrics(metrics):
    with open(METRICS_PATH,'w') as file:
        json.dump(metrics,file,indent=4)
        
    print("\nMetrics save:", METRICS_PATH)
    

# ======================================================================
# MAIN EXECUTION
# ======================================================================

def main():
    print("\nSTUDENT PERFORMANCE PREDICTION")
    print("Starting ML Pipeline......")
    
    df = load_data()
    validate_data(df)
    metrics = train_and_evaluate(df)
    
    save_production_model(df)
    
    save_metrics(metrics)
    
    print("\n===============================")
    print("ML PIPELINE COMPLETED SUCCESSFULLY!")
    print("=================================")
    
    
if __name__ == "__main__":
    main()
    
    
    

    
    
    
    
