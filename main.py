# Step 1: Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.metrics import mean_squared_error,r2_score

data = pd.read_csv("housing.csv")

print("\nDataset info:")
print(data.info())

print("\nBasic statistics:")
print(data.describe())

print("\nMissing values per column:")
print(data.isnull().sum())

plt.figure(figsize=(10,6))
sns.heatmap(data.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values Heatmap")
plt.show()

data.dropna(inplace=True)

categorical_cols = data.select_dtypes(include=['object']).columns
print("Categorical columns:", categorical_cols)

data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

numerical_cols = data.select_dtypes(include=['int64','float64']).columns
print("numerical_cols:",numerical_cols)

x = data.drop("median_house_value", axis=1)
y = data["median_house_value"]

print("First 5 rows:")
print(x.head())

numerical_cols = data.select_dtypes(include=['int64','float64']).columns
print("numerical_cols:",numerical_cols)

data[numerical_cols].hist(bins=30, figsize=(15,10))
plt.suptitle("Numerical Features Distribution")
plt.show()


plt.figure(figsize=(12,8))
sns.heatmap(data[numerical_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


scaler = StandardScaler()
data[numerical_cols] = scaler.fit_transform(data[numerical_cols])
print("standard scalar")
print(data[numerical_cols])


print("\nScaled data preview:")
print(data.head())

x_train,x_test,y_train,y_test=train_test_split(x,y, test_size=0.2, random_state=42)
print(x_train.shape) 
print(y_test.shape)

print(x_test.shape) 
print(y_train .shape)

model=LinearRegression()
model.fit(x_train,y_train)
model.intercept_, model.coef_
predicted_val=model.predict(x_test)
print(predicted_val)

print(mean_squared_error(y_test,predicted_val))

