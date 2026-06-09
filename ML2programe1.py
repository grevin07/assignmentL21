import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import joblib

data=pd.read_csv("insurance.csv")
print(data.head())

le=LabelEncoder()
sex_encoder=LabelEncoder()
smoker_encoder=LabelEncoder()
region_encoder=LabelEncoder()

data["sex"]=le.fit_transform(data["sex"])
data["smoker"]=le.fit_transform(data["smoker"])
data["region"]=le.fit_transform(data["region"])

x=data.drop("charges",axis=1)
y=data["charges"]

x_scaler=StandardScaler()
y_scaler=StandardScaler()
x_scaled=x_scaler.fit_transform(x)
y_scaled=y_scaler.fit_transform(y.values.reshape(-1,1))

x_train,x_test,y_train,y_test=train_test_split(x_scaled,y_scaled,test_size=0.2,random_state=42)

model=LinearRegression()
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
rmse=np.sqrt(mse)
print("Mean Squared Error:",mse)
print("R-squared(R2_Score):",r2)
print("Root Mean Squared Error:",rmse)

joblib.dump(model,"insurance_model.pkl")
joblib.dump(x_scaler,"x_insurance_scaler.pkl")
joblib.dump(y_scaler,"y_insurance_scaler.pkl")

print("Model and Scalers saved successfully.")