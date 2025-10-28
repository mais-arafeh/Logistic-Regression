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
        gradient = (1/m) * X_b.T.dot(error) # .T is transport .dot is dot product
        W -= learning_rate * gradient

    return W

def predict(X, W, threshold=0.5):
    X_b = np.c_[np.ones((X.shape[0], 1)), X]
    return (sigmoid(X_b.dot(W)) >= threshold).astype(int)

if __name__ == "__main__":
    # Load Iris dataset
    iris = load_iris()
    X = iris.data[:, 2:3] 
    y = iris.target

    mask = y != 2
    X = X[mask]
    y = y[mask]

    # Train model
    weights = gradient_descent(X, y, learning_rate=0.1, epochs=1000)

    print("Intercept (w0):", weights[0])
    print("Coefficient (w1):", weights[1])

    # Plot data points
    plt.scatter(X, y, color='blue', label='Data Points')

    # Plot logistic curve
    X_line = np.linspace(min(X), max(X), 100).reshape(100, 1)
    X_line_b = np.c_[np.ones((X_line.shape[0], 1)), X_line]
    y_line = sigmoid(X_line_b.dot(weights))
    plt.plot(X_line, y_line, color='red', label='Logistic Curve')

    plt.xlabel('Petal Length')
    plt.ylabel('Probability')
    plt.title('Logistic Regression on Iris (2 Classes)')
    plt.legend()
    plt.show()
