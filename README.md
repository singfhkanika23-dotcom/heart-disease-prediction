# Heart Disease Prediction App

Streamlit web app powered by Scikit-Learn (`heart_disease_model.pkl`) to estimate heart disease risk, display risk probability, and validate critical clinical inputs.

- Live Demo: https://heart-disease-ml-singfhkanika.streamlit.app
- Tech Stack: Python, NumPy, Pandas, Scikit-Learn, Streamlit

## Features
- Clinical range checks for Resting BP, Cholesterol, and Max Heart Rate before prediction.
- Risk probability progress bar (`predict_proba`) when supported by the model.
- Feature importance / coefficient chart fallback for supported estimators.

## Run Locally
pip install -r requirements.txt
streamlit run app.py

## Disclaimer
Educational and screening demo only — not a substitute for professional medical diagnosis.
