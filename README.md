

💧 Water Quality Prediction System

AI-powered system to predict water pollutant levels and calculate the Water Quality Index (WQI) using Machine Learning. Built with Python + Streamlit + Random Forest, it analyzes CPCB data (2000–2021) and forecasts trends up to 2050 across 22 monitoring stations.

🚀 Features

ML-based prediction of O₂, NO₃, NO₂, SO₄, PO₄, Cl

Water Quality Index (WQI) calculation

Station-wise comparison

Historical trend analysis

Geographical clustering of similar stations

Export results as CSV

🧠 ML Workflow

Feature engineering (seasonal, lag & rolling features)

RobustScaler for stable training

Random Forest (multi-output)

Outlier removal + cross-validation

▶️ Run the App
streamlit run app.py


Train the model (if needed):

python training.py

📁 Files

app.py — Streamlit dashboard

training.py — Model training pipeline

PB_All_2000_2021.csv — Dataset

Model files: .pkl
