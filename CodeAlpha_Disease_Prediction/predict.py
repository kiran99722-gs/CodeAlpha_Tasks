import joblib

# Load model and scaler
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")

print("Enter patient details:")

age = float(input("Age: "))
sex = int(input("Sex (1=Male, 0=Female): "))
cp = int(input("Chest Pain Type (0-3): "))
bp = float(input("Resting Blood Pressure: "))
chol = float(input("Cholesterol: "))
fbs = int(input("Fasting Blood Sugar (1=True, 0=False): "))
restecg = int(input("Rest ECG (0-2): "))
max_hr = float(input("Maximum Heart Rate: "))
exang = int(input("Exercise Induced Angina (1=Yes, 0=No): "))
oldpeak = float(input("Oldpeak: "))
slope = int(input("Slope (0-2): "))
ca = int(input("Number of Major Vessels (0-3): "))
thal = int(input("Thal (1-3): "))

import pandas as pd

patient = pd.DataFrame([{
    "age": age,
    "sex": sex,
    "chest_pain_type": cp,
    "resting_bp": bp,
    "cholestoral": chol,
    "fasting_blood_sugar": fbs,
    "restecg": restecg,
    "max_hr": max_hr,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "num_major_vessels": ca,
    "thal": thal
}])

patient = scaler.transform(patient)

prediction = model.predict(patient)

if prediction[0] == 1:
    print("\nPrediction: Heart Disease Detected")
else:
    print("\nPrediction: No Heart Disease")