import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from multiple_linear_regression import train, mean_squared_error, StandardScaler

df = pd.read_csv('Student_Performance.csv')

# Processing data for training
df['Extracurricular Activities'] = df['Extracurricular Activities'].replace({ 'No': 0, 'Yes': 1}).astype('int64')

# Creating feature and target variables.
X = df.drop(columns=['Performance Index'])
y = df['Performance Index']

# Splitting training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Scaling data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Training
W, b = train(X_train, y_train, epochs=50, L=0.1, eval_period=10)

# Scikit-Learn module linear regression model for cross checking.
model = LinearRegression()
model.fit(X_train, y_train)

# Results
print()
print(f'My model\'s MSE:{mean_squared_error(X_test, y_test, W, b)}')
print(f'Scikit Learn model\'s MSE:{mean_squared_error(X_test, y_test, model.coef_, model.intercept_)}')