import streamlit as st
import requests
import json
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go


# ====================================================================
# CONFIGURATION
# ====================================================================

st.set_page_config(
    page_title="Student Performance AI",
    page_icon = "🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000"

PROJECT_ROOT = Path(__file__).resolve().parent

METRICS_PATH = (
    PROJECT_ROOT
    / "student-marks-predictor"
    / "ml"
    / "models"
    / "models_metrics.json"
)


# ====================================================================
# CUSTOM CSS
# ====================================================================

st.markdown("""
            <style>
            .stApp {
                background-color:#f1f5f9;
            }
            
            [data-testid="stSidebar"] {
                background-color: #FFFFFF;
            }
            
            .block-container {
                padding-top: 2rem;
            }
            
            [data-testid="stMetric"]{
                background-color:#FFFFFF;
                padding:22px;
                border-radius:14px;
                border: 1px solid #e2e8f0;
                box-shadow: 0 2px 8px rgba(0,0,0,0.04);
            }
            
            [data-testid="stMetricValue"] {
                color: #1d4ed8;
            }
            
            
            .stButton button {
                background-color: #2563rb;
                color:white;
                width:100%;
                border-radius:8px;
                height:45px;
                font-weight:bold;
                border:none;
            }
            
            .stButton button:hover {
                background-color: #1d4ed8;
                color: white;
            }
            
            </style>
        """, unsafe_allow_html=True)

# ====================================================================
# LOAD MODEL METRICS
# ====================================================================

def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as file:
            return json.load(file)
    return {}

metrics = load_metrics()


# ====================================================================
# API HEALTH CHECK
# ====================================================================

def check_api():
    try: 
        response = requests.get(
            f'{API_URL}/health',
            timeout = 3
        )
        
        if response.status_code == 200:
            return True
        
        return False
    except requests.exceptions.RequestException:
        return False
    
    
api_status = check_api()

#====================================================================
# PREDICTION HISTORY FUNCTION
#====================================================================

def get_prediction_history():
    try:
        response=requests.get(
            f'{API_URL}/prediction',timeout=10
        )
        
        response.raise_for_status()
        
        return response.json()
    
    except requests.exceptions.RequestException as e:
        st.error(f"Bakend Error:{e}")
        
        return []

# ====================================================================
# DELETE FUNCTION
# ====================================================================
def delete_prediction(prediction_id):
    try:
        response = requests.delete(
            f"{API_URL}/prediction/{prediction_id}",
            timeout=10
        )
        
        response.raise_for_status()
        
        return True
    except requests.exceptions.RequestException as e:
        st.error(f"Delete Failed:{e}")
        return False

# ====================================================================
# SIDEBAR
# ====================================================================

with st.sidebar:
    st.title("🎓 Student AI")
    st.caption("Performance Prediction System")
    st.divider()
    
    page = st.radio(
        "Navigation",["Dashboard","Student Prediction","Model Performance","Prediction History", "About Project"]
    )
    
    st.divider()
    
    if api_status:
        st.success("Backend Connected")
        
    else:
        st.error("Backend Offline")
        
    st.caption("Powered by Python + FastAPI + ML")
    


# ====================================================================
# DASHBOARD
# ====================================================================

if page == "Dashboard":
    st.title("🎓 Student Performance Dashboard")    
    
    st.write(
        "Welcome to the Student Performance"
        "Prediction and Analytics System"
    )
    
    st.divider()
    
    col1,col2,col3 = st.columns(3)
    
    with col1:
        st.metric(
            "ML Algorithm",
            "Linear Regression"
        )
        
    with col2:
        st.metric(
            "Model R² Score",
            metrics.get("r2_score","N/A")
        )
        
    with col3:
        st.metric(
            "Model RMSE",
           metrics.get("rmse","N/A")
        )
        
    st.divider()
    
    st.subheader("System Architecture")
    
    st.info(
        "Streamlit Frontent -> FastAPI Backend"
        "-> Scikit-learn Model -> Prediction Result"
    )
    
    st.subheader("Backend Status")
    
    if api_status:
        st.success("FastAPI is running succesfully!")
        
    else:
        st.warning(
            "Start FastAPI using:"
            "Uvicorn Backend.main:app --reload"
        )
        
# ==========================================
# STUDENT PREDICTION
# ==========================================

elif page == "Student Prediction":
    st.title("📊 Student Performance Prediction")
    
    st.write(
        "Enter Student Information ot predict"
        "the Performance Score"
    )
    
    st.divider()
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            hours_studied = st.number_input("Hour Studied",min_value=0.0, max_value=24.0,value=5.0)
            
            previous_scores=st.number_input(
                "Previous Scores",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )
            
            extracurricular = st.selectbox(
                "Extracurricular Activities",
                ["Yes","No"]
            )

        with col2:
            sleep_hours = st.number_input(
                "Sleep Hours", min_value=0.0, max_value=24.0, value=7.0
            )

            question_papers = st.number_input(
                "Sample Question Papers Practices",
                min_value=0,
                max_value=500,
                value=4
            )
            
        submitted = st.form_submit_button(
            "🚀 Predict Performance"
        )
        
    if submitted:
        payload = {
            "hours_studied":hours_studied,
            "previous_scores":previous_scores,
            "extracurricular_activities":extracurricular,
            "sleep_hours":sleep_hours,
            "sample_question_papers_practiced":
                question_papers
        }
        
        try:
            with st.spinner(
                "ML Model si generating prediction...."
            ):
                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=10
                )
            if response.status_code==200:
                result = response.json()
                
                prediction = result[
                    "predicted_performance_index"
                ]
                
                st.success(
                    "Prediction generated sucessfully!"
                )
                
                st.divider()
                
                st.subheader("Prediction Result")
                
                col1,col2 = st.columns(2)
                
                with col1:
                    st.metric(
                        "Predicted Performance Index",
                        prediction
                    )
                    
                with col2:
                    st.metric(
                        "ML Algorithm",
                        result["algorithm"]
                    )
                    
                st.info(
                    "This is a model-generated prediction,"
                    "not a guaranteed examination score"
                )
            
            else:
                st.error(f"API Error {response.status_code}") 
                
                st.code(response.text)
                
        except requests.exceptions.RequestException as error:
            st.error(
                f"Backend connection failde: {error}"
            )
                
                
# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":
    st.title("📈 Model Performance")
    
    st.write(
        "Evalution result from the trained"
        "Linear Regression Model."
    )
    
    if metrics:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("MAE", metrics.get("mae","N/A"))
        
        with col2:
            st.metric("MSE", metrics.get("mse","N/A"))
            
        with col3:
            st.metric("RMSE", metrics.get("rmse","N/A"))
            
        metric_name = ["MAE", "RMSE"]
        
        metric_values = [
            metrics.get('mae',0),
            metrics.get('rmse',0)
        ]
        
        fig = go.Figure(
            data=[
                go.Bar(
                    x=metric_name,
                    y=metric_values
                )
            ]
        )
            
        fig.update_layout(
            title="Regression Error Metrics",
            yaxis_title="Error Value",
            template="plotly_white"
        )
        
        st.plotly_chart(
            fig,
            use_container_width=True
        )
    
    else:
        st.warning(
            "Model metrics not found."
            "Run the training script first."
        )
        
        
        
# =====================================================================
#  PREDICTION HISTORY
# =====================================================================

elif page == "Prediction History":
    st.title("📊 Prediction History")
    
    st.write("View all previously generated student predictions.")
    
    records = get_prediction_history()
    
    if records:
        df = pd.DataFrame(records)
        
        df["created_at"] = pd.to_datetime(df["created_at"])
        
        # Total Prediction
        st.metric(
            "Total Predictions",
            len(df)
        )
        
        st.divider()
        
        # Search
        search = st.text_input("Search by Prediction ID")
        
        if search:
            df = df[df["id"].astype(str).str.contains(search, case=False)]
            
        
        # Algorithm Filter 
        
        algorithm = ['All'] + sorted(
            df["algorithm"].dropna().unique().tolist()
        )
        
        selected_algorithm = st.selectbox(
            "Filter by Algorithm",algorithm
        )
        
        if selected_algorithm != "All":
            df = df[df['algorithm'] == selected_algorithm]
            
        # Performance Filter 
        if not df.empty:
            min_score = float(
                df["predicted_performance_index"].min()
            )    
            
            max_score=float(
                df["predicted_performance_index"].max()
            )
            
            score_range = st.slider(
                "Performance Index Range",
                min_value=min_score,
                max_value=max_score,
                value=(min_score,max_score)
            )
            
            df = df[
                df["predicted_performance_index"].between(
                    score_range[0],
                    score_range[1]
                )
            ]
            
            # Data Filter 
            
            if not df.empty:
                start_date = st.date_input(
                    "Start Date",
                    value=df["created_at"].min().date()
                )
                
                end_date=st.date_input(
                    "End Date",
                    value=df["created_at"].max().date()
                )
                
                if start_date > end_date:
                    st.error("Start date cannot be affter end date.")
                    
                else:
                    df = df[
                        df["created_at"].dt.date.between(
                            start_date,end_date

                        )
                    ]
            
        st.subheader("Filtered Records")    
        st.write(f"Showing {len(df)} records")
            
            
        
        # Display Records
        st.subheader("All Predictions")
        
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        # CSV Downlaod
        
        csv = df.to_csv(index=False).encode("utf-8")
        
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="student_prediction_history.csv",
            mime="text/csv"
        )
    
    else:
        st.info("No prediction records found.")


    st.divider()
    st.subheader("🗑️ Delete Prediction")
    
    if records:
        record_ids = sorted(
            [record['id'] for record in records],
            reverse = True
        )
        
        selected_id = st.selectbox(
            "Select Prediction ID to Delete",
            record_ids
        )

        confirm = st.checkbox(
            "I canfirm that I want to delete this record"
        )
        
        if st.button("Delete Selected Record"):
            if confirm:
                if delete_prediction(selected_id):
                    st.success(
                        f"Prediction #{selected_id} deleted successfully!"
                    )
                    
                    st.rerun()
                else:
                    st.warning("Please confirm before deleting.")
                



# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About This Project")

    st.markdown("""
    ### Student Performance Prediction & Analytics System

    An end-to-end Machine Learning application
    developed using Python.

    **Technologies:**

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - FastAPI
    - Streamlit
    - Plotly

    **Machine Learning Algorithm:**

    Linear Regression

    **Architecture:**

    Streamlit → FastAPI → ML Pipeline → Prediction
    """)

    st.caption(
        "Developed as an AI/ML Engineering project."
    )
    
    
