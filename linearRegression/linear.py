import numpy as np
class LinearRegression:
    def __init__(self,lr = 0.01,n_iters = 1000):
        self.weights = None
        self.bias = None
        self.lr = lr
        self.n_iters = n_iters

    def fit(self,X,y):
        n_samples,n_features = X.shape #dimensions of X
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            #predicting with current weights
            y_pred = np.dot(X,self.weights) + self.bias # y = Wx + b
            #compute gradients
            dw = (1/n_samples) * np.dot(X.T,(y_pred - y ))
            db = (1/n_samples) * np.sum(y_pred - y)
            #update weights and bias
            self.weights = self.weights - self.lr * dw
            self.bias = self.bias - self.lr * db

    #by this model training is done so now we can do prediction
    def predict(self,X):
          y_pred = np.dot(X,self.weights) + self.bias # y = Wx + b
          return y_pred