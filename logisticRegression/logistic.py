import numpy as np

class LogisticRegression:
    def __init__(self,lr = 0.001,n_iters = 1000):
        self.weights = None
        self.bias = None
        self.lr = lr
        self.n_iters = n_iters

    def fit(self,X , y):
        n_samples,n_features = X.shape
        self.weights = np.zeros(self.features)
        self.bias = 0

        for _ in range(self.n_iters):
            predictions = np.dot(X, self.weights) + self.bias