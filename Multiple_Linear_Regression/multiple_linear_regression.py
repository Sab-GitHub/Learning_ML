import numpy as np

def mean_squared_error(X, y, weights, intercept):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    error = np.mean((y - (X @ weights + intercept)) ** 2)
    return error

def train(X_train, y_train, epochs=1000, L=0.001, eval_period=None):
    X_train = np.asarray(X_train, dtype=np.float64) # Convert datasets into float arrays to avoid overflow issues.
    y_train = np.asarray(y_train, dtype=np.float64)

    n, coeff_nums = X_train.shape
    W = np.zeros(coeff_nums)
    b = 0

    for epoch in range(epochs):
        pred_y_error = y_train - (X_train @ W + b)
        dW = (-2 / n) * X_train.T @ pred_y_error
        db = (-2 /n) * np.sum(pred_y_error)

        W = W - L * dW
        b = b - L * db

        if eval_period and epoch % eval_period == 0:
            print(f'[{epoch}]: {mean_squared_error(X_train, y_train, W, b)}')

    return W, b

class StandardScaler():
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
        self.std[self.std == 0] = 1 # If any standard deviation is 0, set it to 1 to avoid division by 0.
        return self

    def transform(self, X):
        if self.mean is None or self.std is None:
            raise RuntimeError('Scaler not fitted.')

        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean) / self.std

    def fit_transform(self, X):
        self.fit(X)
        return (X - self.mean) / self.std