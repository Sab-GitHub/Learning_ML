import numpy as np

def mse(y, pred_y):
    n = len(y)
    error = np.sum((y - pred_y) ** 2) / n
    return error

def train(x_train, y_train, epochs=1000, learning_rate=0.01, eval_period = None):
    n = len(x_train)
    m, b = 0, 0

    for epoch in range(epochs):
        pred_y_error = y_train - (m * x_train + b)

        dm = (-2 / n) * np.sum(x_train * pred_y_error) # Partial derivative of 'E' w.r.t 'm'
        db = (-2 / n) * np.sum(pred_y_error) # Partial derivative of 'E' w.r.t 'b'

        m = m - learning_rate * dm
        b = b - learning_rate * db

        if eval_period and epoch % eval_period == 0:
            print(f'[{epoch}]: {mse(y_train, m * x_train + b)}')

    return m, b
