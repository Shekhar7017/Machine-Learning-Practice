from sqlalchemy import Column, Integer, Float, String, DateTime
from sqlalchemy.sql import func

from backend.database import Base

class PredictionHistory(Base):
    __tablename__ = "prediction_history"
    
    id = Column(Integer, primary_key=True, index=True)
    
    hours_studied = Column(Float)
    
    previous_scores = Column(Float)
    
    extracurricular_activities = Column(String)
    
    sleep_hours = Column(Float)
    
    question_papers = Column(Integer)
    
    predicted_performance_index = Column(Float)
    
    algorithm = Column(String)
    
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )