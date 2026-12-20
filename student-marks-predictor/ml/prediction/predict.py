import joblib
import pandas as pd

from pathlib import Path

# ==================================================================
# MODEL PATH
# =================================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_DIR = CURRENT_FILE.parents[3]

MODEL_PATH = (
    PROJECT_DIR / "student-marks-predictor" / "ml" / "models" / "student_marks_predictor.joblib"
)


# =====================================================================
# LOAD TRAINED MODEL
# =====================================================================

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained ML Model Is not Found."
            "Run train_model.py first."
        )
    model = joblib.load(MODEL_PATH)
    
    return model

# =====================================================================
# MODEL PREDICTION
# =====================================================================

def prediction(student_data):
    model = load_model()
    
    input_df = pd.DataFrame([student_data])
    
    predict = model.predict(input_df)
    
    return round(float(predict[0]),2)

# =====================================================================
# TEST PREDICTION
# =====================================================================

if __name__ == '__main__':
    sample = {
        "Hours Studied": 5,
        "Previous Scores": 75,
        "Extracurricular Activities": "Yes",
        "Sleep Hours": 7,
        "Sample Question Papers Practiced": 4
    }
    
    result = prediction(sample)
    
    print("\nPredicted Student Result")
    
    print("\nPredicted Performance Index:",result)