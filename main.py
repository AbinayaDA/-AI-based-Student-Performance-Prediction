# Student Performance Prediction Project

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("student_data.csv")

print("\nDataset Preview:")
print(data.head())

# Features and target
X = data[['StudyHours', 'Attendance', 'SleepHours']]
y = data['Marks']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Compare actual vs predicted
result = pd.DataFrame({
    'Actual Marks': y_test,
    'Predicted Marks': predictions
})

print("\nPrediction Results:")
print(result)

# Error
error = mean_absolute_error(y_test, predictions)
print("\nMean Absolute Error:", round(error, 2))

# User input
study_hours = float(input("\nEnter study hours: "))
attendance = float(input("Enter attendance percentage: "))
sleep_hours = float(input("Enter sleep hours: "))

predicted_marks = model.predict([[study_hours, attendance, sleep_hours]])

print("\nPredicted Marks:", round(predicted_marks[0], 2))

# Visualization
plt.scatter(data['StudyHours'], data['Marks'])
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")
plt.show()
