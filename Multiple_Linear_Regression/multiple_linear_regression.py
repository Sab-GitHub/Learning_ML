import numpy as np

def mean_squared_error(X_test, y_test, weights, coeff):
    n = len(y_test)
    error = np.sum((y_test - (X_test @ weights + coeff)) ** 2) / n
    return error

def train(X_train, y_train, epochs=1000, L=0.001, eval_period=None):
    X_train, y_train = np.asarray(X_train), np.asarray(y_train) # Converting pandas series into numpy arrays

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
