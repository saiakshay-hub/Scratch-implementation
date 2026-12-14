import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn import datasets
import matplotlib.pyplot as plt
from sympy import Li
from linear import LinearRegression

X,y = datasets.make_regression(n_samples=100,n_features=10,noise=20,random_state=42)

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LinearRegression()
model.fit(X_train,y_train)

prediction = model.predict(X_test)

mse = np.mean((y_test-prediction)**2)

print(f"mean squared error : {mse:.2f}")
print(f"learned weights : {model.weights}")
print(f"learned bias : {model.bias}")