import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from multiple_linear_regression import train, mean_squared_error

df = pd.read_csv('Student_Performance.csv')

# Processing data for training
df['Extracurricular Activities'] = df['Extracurricular Activities'].replace({ 'No': 0, 'Yes': 1})

# Creating feature and target variables.
X = df.drop(columns=['Performance Index'])
y = df['Performance Index']

# Splitting training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Training
W, b = train(X_train, y_train, epochs=1000, L=0.001, eval_period=100)

# Results
print(mean_squared_error(X_test, y_test, W, b))