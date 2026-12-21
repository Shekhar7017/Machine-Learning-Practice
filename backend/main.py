from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import joblib
import traceback
import pandas as pd

# ======================================================================
# APPLICATION CONFIGURATION
# ======================================================================

app = FastAPI(
    title = 'Student Performance Prediction API',
    description='ML-Powered Student Performance Prediction System',
    version='1.0.0'
)

# ======================================================================
# MODEL CONFIGURATION
# ======================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (PROJECT_ROOT / "student-marks-predictor" / "ml" / "models" / "student_marks_predictor.joblib")

# =====================================================================
# LOAD MODEL 
# ======================================================================

try:
    model = joblib.load(MODEL_PATH)
except Exception as  error:
    raise RuntimeError(f"Unable to load ML model: {error}")

# =====================================================================
# INPUT VALIDATION
# =====================================================================

class StudentData(BaseModel):
    hours_studied: float = Field(ge=0, le=24)
    
    previous_scores: float = Field(ge=0, le=100)
    
    extracurricular_activities: str = Field(pattern="^(Yes|No)$")
    
    sleep_hours: float = Field(ge=0, le=24)
    
    sample_question_papers_practiced: int = Field(ge=0, le=1000)
    
# ===================================================================
# HEALTH CHECK
# ===================================================================

@app.get('/health')
def health_check():
    return {
        "status":"healthy",
        "model_loaded":model is not None
    }
    
# ===================================================================
# PREDICTION API
# ===================================================================

@app.post("/predict")
def predict(data: StudentData):

    try:

        input_data = pd.DataFrame([{

            "Hours Studied": data.hours_studied,

            "Previous Scores": data.previous_scores,

            "Extracurricular Activities":
                data.extracurricular_activities,

            "Sleep Hours": data.sleep_hours,

            "Sample Question Papers Practiced":
                data.sample_question_papers_practiced

        }])

        # DEBUG: Check model and input columns

        print("\nModel Expected Columns:")
        print(model.feature_names_in_)

        print("\nInput DataFrame Columns:")
        print(input_data.columns.tolist())

        # Check missing features

        expected_columns = set(model.feature_names_in_)

        actual_columns = set(input_data.columns)

        missing_columns = expected_columns - actual_columns

        if missing_columns:

            raise ValueError(
                f"Missing features: {missing_columns}"
            )

        # Generate prediction

        prediction = model.predict(input_data)

        predicted_value = round(
            float(prediction[0]), 2
        )

        return {

            "success": True,

            "predicted_performance_index":
                predicted_value,

            "algorithm": "Linear Regression"

        }

    except Exception as error:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )