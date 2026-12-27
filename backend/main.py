from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field, ConfigDict
from pathlib import Path
import joblib
import traceback
import pandas as pd
from datetime import datetime
from sqlalchemy.orm import Session
from backend.database import Base, engine, get_db
from backend.models import PredictionHistory

# ======================================================================
# APPLICATION CONFIGURATION

# ======================================================================

app = FastAPI(
    title = 'Student Performance Prediction API',
    description='ML-Powered Student Performance Prediction System',
    version='1.0.0'
)

Base.metadata.create_all(bind=engine)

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
    
    
    
# ==================================================================
# SCHEMA RESPONSE
# ==================================================================

class PredictionHistoryResponse(BaseModel):
    model_config = ConfigDict(from_attribute=True)
    
    id:int
    hours_studied:float
    previous_scores:float
    extracurricular_activities:str
    sleep_hours:float
    question_papers:int
    predicted_performance_index:float
    algorithm:str
    created_at:datetime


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
def predict(data: StudentData, db:Session = Depends(get_db)):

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
        
        record = PredictionHistory(
            hours_studied = data.hours_studied,
            previous_scores=data.previous_scores,
            extracurricular_activities=data.extracurricular_activities,
            sleep_hours=data.sleep_hours,
            question_papers=data.sample_question_papers_practiced,
            predicted_performance_index=predicted_value,
            algorithm="Linear Regression"
            
        )
        
        db.add(record)
        db.commit()
        db.refresh(record)

        return {

            "success": True,
            
            "prediction_id":record.id,
            
            "predicted_performance_index":
                predicted_value,

            "algorithm": "Linear Regression",
            
            "message":"Prediction saved successfully"

        }

    except Exception as error:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
        
@app.get("/prediction",response_model=list[PredictionHistoryResponse])
def get_prediction(db:Session = Depends(get_db)):
    records=(
        db.query(PredictionHistory)
        .order_by(PredictionHistory.id.desc())
        .all()
    )
    
    return records 


@app.delete("/prediction/{prediction_id}")
def delete_prediction(
    prediction_id: int,
    db:Session = Depends(get_db)
):
    record = db.query(PredictionHistory).filter(PredictionHistory.id == prediction_id).first()
    if record is None:
        raise HTTPException(
            status_code=404,
            details="Prediction record not found"
        )
    try:
        db.delete(record)
        db.commit()
        
        return {
            "success":True,
            "message":"Prediction deleted successfully",
            "deleted": prediction_id
        }
        
    except Exception:
        db.rollback()
        
        raise HTTPException(
            status_code=500,
            details="Unable to delete prediction"
        )
        