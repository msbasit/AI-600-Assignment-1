import numpy as np


# Activation functions and their derivatives for forward pass and backward pass
def sigmoid(z):
    """
    Numerically stable sigmoid activation function.
    Returns elementwise sigmoid of input z.
    """
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z))
    )

def sigmoid_derivative(a):
    """
    Derivative of sigmoid activation function.
    a: sigmoid(z) output
    """
    return a * (1.0 - a)

def softmax(z):
    """
    Numerically stable softmax for multi-class output.
    z: shape (N, K) or (batch, classes)
    Returns: softmax probabilities, same shape as z.
    """
    z_shift = z - z.max(axis=1, keepdims=True)
    exp_z   = np.exp(z_shift)
    return exp_z / exp_z.sum(axis=1, keepdims=True)

def softmax_derivative(softmax_output):
    """
    Derivative (Jacobian) of softmax for a single sample.
    Not used in cross-entropy + softmax, but provided for completeness.
    """
    s = softmax_output.reshape(-1, 1)
    return np.diagflat(s) - np.dot(s, s.T)

def relu(z):
    """
    ReLU activation function: elementwise max(0, z)
    """
    return np.maximum(0.0, z)

def relu_derivative(z):
    """
    Derivative of ReLU activation function.
    Returns 1 where z > 0, else 0.
    """
    return (z > 0).astype(np.float32)
