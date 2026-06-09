import pandas as pd
import joblib

model=joblib.load("insurance_model.pkl")
x_scaler=joblib.load("x_insurance_scaler.pkl")
y_scaler=joblib.load("y_insurance_scaler.pkl")

age=int(input("Enter age:"))
sex=int(input("Enter sex(0 for female,1 for male):"))
bmi=float(input("Enter BMI:"))
children=int(input("Enter number of children:"))
smoker=int(input("Enter smoker status(0 for non-smoker,1 for smoker):"))
region=int(input("Enter region(0 for northeast,1 for northwest,2 for southeast,3 for southwest):"))

new_data=[age,sex,bmi,children,smoker,region]
new_data_scaled=x_scaler.transform([new_data])
predicted_charge_scaled=model.predict(new_data_scaled)
predicted_charge=y_scaler.inverse_transform(predicted_charge_scaled)

print("Predicted Insurance Charge:",predicted_charge[0][0])