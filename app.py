import pickle
import numpy as np
import pandas as pd
import streamlit as st

with open('heart_disease_model.pkl', 'rb') as file:
    model = pickle.load(file)

st.set_page_config(page_title='Heart Disease Predictor', page_icon='❤️')
st.title('❤️ Heart Disease Prediction App')
st.write('Neeche di gayi medical details bharein aur result check karein:')

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input('Age (Umra)', min_value=1, max_value=120, value=45)
    trestbps = st.number_input('Resting Blood Pressure', min_value=50, max_value=260, value=120)
    restecg = st.selectbox('Resting ECG (0-2)', [0, 1, 2])
    oldpeak = st.number_input('ST Depression (oldpeak)', min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    thal = st.selectbox('Thalassemia (0-3)', [0, 1, 2, 3])

with col2:
    sex = st.selectbox(
        'Sex (1=Male, 0=Female)',
        [1, 0],
        format_func=lambda x: 'Male' if x == 1 else 'Female',
    )
    chol = st.number_input('Cholesterol (mg/dl)', min_value=70, max_value=700, value=200)
    thalach = st.number_input('Max Heart Rate Achieved', min_value=40, max_value=250, value=150)
    slope = st.selectbox('Slope of Peak Exercise (0-2)', [0, 1, 2])

with col3:
    cp = st.selectbox('Chest Pain Type (0-3)', [0, 1, 2, 3])
    fbs = st.selectbox('Fasting Blood Sugar > 120 (1=Yes, 0=No)', [0, 1])
    exang = st.selectbox('Exercise Induced Angina (1=Yes, 0=No)', [0, 1])
    ca = st.selectbox('Major Vessels (0-4)', [0, 1, 2, 3, 4])

FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal',
]

if st.button('Predict Heart Disease'):
    validation_errors = []
    if trestbps < 70 or trestbps > 220:
        validation_errors.append('Resting BP usually 70–220 mm Hg ke beech hota hai.')
    if chol < 100 or chol > 600:
        validation_errors.append('Cholesterol usually 100–600 mg/dl ke beech hota hai.')
    if thalach < 50 or thalach > 220:
        validation_errors.append('Max Heart Rate usually 50–220 bpm ke beech hota hai.')

    if validation_errors:
        for err in validation_errors:
            st.warning(f'⚠️ Input check: {err}')
        st.stop()

    input_df = pd.DataFrame([[
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak, slope, ca, thal,
    ]], columns=FEATURE_NAMES)

    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.error(
            '⚠️ Result: Is patient ko **Heart Disease** hone ka khatra hai. Kripya '
            'doctor se salah lein.'
        )
    else:
        st.success('✅ Result: Is patient ko **Heart Disease nahi** hai (Low Risk).')

    if hasattr(model, 'predict_proba'):
        prob = float(model.predict_proba(input_df)[0][1])
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption(f'Estimated Risk Probability: {prob * 100:.1f}%')

    estimator = getattr(model, 'named_steps', {}).get('model', model)
    if hasattr(estimator, 'feature_importances_'):
        imp = pd.Series(estimator.feature_importances_, index=FEATURE_NAMES)
        st.subheader('Top Influential Features')
        st.bar_chart(imp.sort_values(ascending=False).head(6))
    elif hasattr(estimator, 'coef_'):
        coef = pd.Series(estimator.coef_[0], index=FEATURE_NAMES).abs()
        st.subheader('Top Influential Features (Magnitude)')
        st.bar_chart(coef.sort_values(ascending=False).head(6))

    st.caption('Note: Yeh demo ML prediction hai; medical diagnosis ke liye doctor se consult karein.')
