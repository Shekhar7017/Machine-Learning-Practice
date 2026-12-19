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

FEATURES = ["Hours Studied", "Previous Score", "Extracurricular Activities", "Sleep Hours", "Sample Questions Papers Predicted"]
TARGET = "Performance Score"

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
