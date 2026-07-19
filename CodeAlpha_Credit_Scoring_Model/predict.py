import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("credit_model.pkl")
scaler = joblib.load("scaler.pkl")

print("Enter Applicant Details")

age = int(input("Age: "))
sex = input("Sex (male/female): ").lower()
job = int(input("Job (0-3): "))
housing = input("Housing (own/rent/free): ").lower()
saving = input("Saving accounts (little/moderate/rich/quite rich): ").lower()
checking = input("Checking account (little/moderate/rich): ").lower()
credit = int(input("Credit amount: "))
duration = int(input("Duration (months): "))
purpose = input("Purpose: ").lower()

# Encode inputs (same mapping as training)
sex_map = {"male": 1, "female": 0}
housing_map = {"own": 1, "rent": 2, "free": 0}
saving_map = {"little": 0, "moderate": 1, "quite rich": 2, "rich": 3}
checking_map = {"little": 0, "moderate": 1, "rich": 2}
purpose_map = {
    "car": 0,
    "radio/tv": 1,
    "education": 2,
    "furniture/equipment": 3,
    "business": 4,
    "domestic appliances": 5,
    "repairs": 6,
    "vacation/others": 7
}

data = pd.DataFrame([{
    "Age": age,
    "Sex": sex_map.get(sex, 0),
    "Job": job,
    "Housing": housing_map.get(housing, 0),
    "Saving accounts": saving_map.get(saving, 0),
    "Checking account": checking_map.get(checking, 0),
    "Credit amount": credit,
    "Duration": duration,
    "Purpose": purpose_map.get(purpose, 0)
}])

data = scaler.transform(data)

prediction = model.predict(data)

if prediction[0] == 1:
    print("\nPrediction: Good Credit Risk")
else:
    print("\nPrediction: Bad Credit Risk")