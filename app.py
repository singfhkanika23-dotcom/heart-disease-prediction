import pickle
import numpy as np
import streamlit as st

with open('heart_disease_model.pkl', 'rb') as file:
  model = pickle.load(file)

st.set_page_config(page_title='Heart Disease Predictor', page_icon='❤️')
st.title('❤️ Heart Disease Prediction App')
st.write('Neeche di gayi medical details bharein aur result check karein:')

col1, col2, col3 = st.columns(3)

with col1:
  age = st.number_input('Age (Umra)', min_value=1, max_value=120, value=45)
  trestbps = st.number_input('Resting Blood Pressure', value=120)
  restecg = st.selectbox('Resting ECG (0-2)', [0, 1, 2])
  oldpeak = st.number_input('ST Depression (oldpeak)', value=1.0)
  thal = st.selectbox('Thalassemia (0-3)', [0, 1, 2, 3])

with col2:
  sex = st.selectbox(
      'Sex (1=Male, 0=Female)',
      [1, 0],
      format_func=lambda x: 'Male' if x == 1 else 'Female',
  )
  chol = st.number_input('Cholesterol (mg/dl)', value=200)
  thalach = st.number_input('Max Heart Rate Achieved', value=150)
  slope = st.selectbox('Slope of Peak Exercise (0-2)', [0, 1, 2])

with col3:
  cp = st.selectbox('Chest Pain Type (0-3)', [0, 1, 2, 3])
  fbs = st.selectbox('Fasting Blood Sugar > 120 (1=Yes, 0=No)', [0, 1])
  exang = st.selectbox('Exercise Induced Angina (1=Yes, 0=No)', [0, 1])
  ca = st.selectbox('Major Vessels (0-4)', [0, 1, 2, 3, 4])

if st.button('Predict Heart Disease'):
  input_data = np.array([[
      age,
      sex,
      cp,
      trestbps,
      chol,
      fbs,
      restecg,
      thalach,
      exang,
      oldpeak,
      slope,
      ca,
      thal,
  ]])
  prediction = model.predict(input_data)

  if prediction[0] == 1:
    st.error(
        '⚠️ Result: Is patient ko **Heart Disease** hone ka khatra hai. Kripya'
        ' doctor se salah lein.'
    )
  else:
    st.success(
        '✅ Result: Is patient ko **Heart Disease nahi** hai (Low Risk).'
    )
    feature_names = [
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ]

    if hasattr(model, "predict_proba") and "input_data" in locals():
        prob = model.predict_proba(input_data)[0][1]
        st.progress(min(max(float(prob), 0.0), 1.0))
        st.caption(f"Estimated Risk Probability: {prob * 100:.1f}%")

    estimator = getattr(model, "named_steps", {}).get("model", model)
    if "pd" in globals():
        if hasattr(estimator, "feature_importances_"):
            imp = pd.Series(estimator.feature_importances_, index=feature_names)
            st.subheader("Top Influential Features")
            st.bar_chart(imp.sort_values(ascending=False).head(6))
        elif hasattr(estimator, "coef_"):
            coef = pd.Series(estimator.coef_[0], index=feature_names).abs()
            st.subheader("Top Influential Features (Magnitude)")
            st.bar_chart(coef.sort_values(ascending=False).head(6))



  
