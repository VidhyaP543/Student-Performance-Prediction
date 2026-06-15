import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("student.csv")

print("First 5 Rows:")
print(df.head())

# Data Cleaning
print("\nMissing Values:")
print(df.isnull().sum())

df = df.dropna()

# Exploratory Data Analysis (EDA)
print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Histogram
plt.figure(figsize=(6,4))
sns.histplot(df['Marks'], bins=10)
plt.title("Distribution of Marks")
plt.show()

# Scatter Plot
plt.figure(figsize=(6,4))
sns.scatterplot(x='Attendance', y='Marks', data=df)
plt.title("Attendance vs Marks")
plt.show()

# Features and Target
X = df[['Attendance', 'StudyHours']]
y = df['Marks']

# Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ===============================================
# Model 1 : Linear Regression
# ===============================================

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)

print("\n===== Linear Regression Results =====")
print("Mean Absolute Error:", lr_mae)
print("R2 Score:", lr_r2)

# Actual vs Predicted
plt.figure(figsize=(6,4))
plt.scatter(y_test, lr_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Linear Regression: Actual vs Predicted")
plt.show()

# ===============================================
# Model 2 : Decision Tree Regressor
# ===============================================

from sklearn.tree import DecisionTreeRegressor

dt_model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_mae = mean_absolute_error(y_test, dt_pred)
dt_r2 = r2_score(y_test, dt_pred)

print("\n===== Decision Tree Results =====")
print("Mean Absolute Error:", dt_mae)
print("R2 Score:", dt_r2)

# Actual vs Predicted
plt.figure(figsize=(6,4))
plt.scatter(y_test, dt_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Decision Tree: Actual vs Predicted")
plt.show()

# ===============================================
# Compare Models
# ===============================================

print("\n===== Model Comparison =====")

if lr_r2 > dt_r2:
    print("Best Model: Linear Regression")
else:
    print("Best Model: Decision Tree Regressor")

print("\nTask1 Completed Successfully!")
