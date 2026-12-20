import pickle
import pandas as pd

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

with open("heart_disease_model.pkl", "rb") as file:
    model = pickle.load(file)

sample = pd.DataFrame(
    [[45, 1, 0, 120, 200, 0, 0, 150, 0, 1.0, 0, 0, 0]],
    columns=FEATURE_NAMES,
)

pred = model.predict(sample)
assert len(pred) == 1 and pred[0] in (0, 1)

if hasattr(model, "predict_proba"):
    prob = model.predict_proba(sample)[0][1]
    assert 0.0 <= prob <= 1.0
