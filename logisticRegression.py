import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def gradient_descent(X, y, learning_rate=0.01, epochs=1000):
    m, n = X.shape
    W = np.zeros(n + 1)  # thetas
    X_b = np.c_[np.ones((m, 1)), X]  # add bias

    for epoch in range(epochs):
        z = X_b.dot(W)
        y_pred = sigmoid(z)
        error = y_pred - y
        gradient = (1/m) * X_b.T.dot(error)
        W -= learning_rate * gradient
    return W

if __name__ == "__main__":
    # Load Iris dataset
    iris = load_iris()
    X = iris.data[:, 2:4]  
    y = iris.target
    
    mask = (y == 0) | (y == 1)
    X = X[mask]
    y = y[mask]

    weights = gradient_descent(X, y, learning_rate=0.1, epochs=1000)
    print("Weights:", weights)

    plt.scatter(X[y==0][:,0], X[y==0][:,1], color='blue', label='Class 0')
    plt.scatter(X[y==1][:,0], X[y==1][:,1], color='green', label='Class 1')

    x1 = np.linspace(min(X[:,0])-0.5, max(X[:,0])+0.5, 100)
    x2 = -(weights[0] + weights[1]*x1) / weights[2] 
    plt.plot(x1, x2, color='red', label='Decision Boundary')

    plt.xlabel('Petal Length')
    plt.ylabel('Petal Width')
    plt.title('Logistic Regression on Iris (2 Classes)')
    plt.legend()
    plt.show()
