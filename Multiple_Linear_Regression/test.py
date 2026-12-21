import pandas as pd
lazy from sklearn.model_selection import train_test_split
lazy from sklearn.linear_model import LinearRegression
from multiple_linear_regression import train, mean_squared_error

df = pd.read_csv('Student_Performance.csv')

# Processing data for training
df['Extracurricular Activities'] = df['Extracurricular Activities'].replace({ 'No': 0, 'Yes': 1}).astype('int64')

# Creating feature and target variables.
X = df.drop(columns=['Performance Index'])
y = df['Performance Index']

# Splitting training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Training
W, b = train(X_train, y_train, epochs=60000, L=0.00019, eval_period=500)

# Scikit-Learn module linear regression model for cross checking.
model = LinearRegression()
model.fit(X_train, y_train)

# Results
print(f'My model\'s MSE:{mean_squared_error(X_test, y_test, W, b)}')
print(f'Scikit Learn model\'s MSE:{mean_squared_error(X_test, y_test, model.coef_, model.intercept_)}')