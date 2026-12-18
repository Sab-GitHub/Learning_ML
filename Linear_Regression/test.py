import pandas as pd
import matplotlib.pyplot as plt
from linear_regression import train, mse
from sklearn.linear_model import LinearRegression

# import data
df = pd.read_csv('Salary_dataset.csv')
x = df['YearsExperience']
y = df['Salary']
n = len(x)

# Splitting training and testing data.
x_train, x_test = x[: int(n * 0.7)], x[int(n * 0.7) :]
y_train, y_test = y[: int(n * 0.7)], y[int(n * 0.7) :]

# Train my model
m, b = train(x_train, y_train, 3200, 0.01, 100)

# Train sklearn linear regression model for cross checking.
model = LinearRegression()
model.fit(x_train.to_frame(), y_train)

# Results
my_model_pred = m * x_test + b
sklearn_pred = model.predict(x_test.to_frame())

print(f'My model\'s MSE: {mse(y_test, my_model_pred)}')
print(f'Scikit-Learn model\'s MSE: {mse(y_test, sklearn_pred)}')
print()

print(f'My model -> m: {m}, b: {b}')
print(f'Scikit-Learn model -> m: {model.coef_}, b: {model.intercept_}')

plt.scatter(x_test, y_test)
plt.plot(x_test, my_model_pred, color='red')
plt.plot(x_test, sklearn_pred, color='blue')
plt.show()