def initialize_weights(d, H1, H2, K, activation):
    """
    Initialize weights using:
      - He initialization  for ReLU:    scale = sqrt(2 / fan_in)
      - Xavier initialization for Sigmoid: scale = sqrt(2 / (fan_in + fan_out))

    Why not just zeros? If all weights are zero, all neurons compute
    the same thing and the network never learns different features.
    Random initialization breaks this symmetry.

    Biases are initialized to zero — this is fine because the random
    weights already break symmetry.

    Returns a dict with W1, b1, W2, b2, W3, b3.
    """
    params = {}
    layer_dims = [(d, H1), (H1, H2), (H2, K)]
    for l, (fan_in, fan_out) in enumerate(layer_dims, start=1):
        is_output = (l == 3)
        if activation == 'relu' and not is_output:
            scale = np.sqrt(2.0 / fan_in)
        else:
            scale = np.sqrt(2.0 / (fan_in + fan_out))
        params[f'W{l}'] = (np.random.randn(fan_out, fan_in).astype(np.float32) * scale)
        params[f'b{l}'] = np.zeros((fan_out, 1), dtype=np.float32)
    return params

def update_weights(params, grads, lr):
    """
    Update weights using the calculated gradients and learning rate
    Move every weight one small step in the direction that reduces loss.
    """
    for l in range(1, 4):
        params[f'W{l}'] -= lr * grads[f'dW{l}']
        params[f'b{l}'] -= lr * grads[f'db{l}']
    return params

import numpy as np
from activation import sigmoid, sigmoid_derivative, relu, relu_derivative, softmax


def forward_pass(X, params, activation):
    """
    Forward pass through the two-layer MLP.
    Returns predictions and intermediate values for backprop.
    """
    g = sigmoid if activation == 'sigmoid' else relu

    W1, b1 = params['W1'], params['b1']
    W2, b2 = params['W2'], params['b2']
    W3, b3 = params['W3'], params['b3']

    # Layer 1
    z1 = W1 @ X.T + b1                      # (H1, N)
    a1 = g(z1)                              # (H1, N)

    # Layer 2
    z2 = W2 @ a1  + b2                      # (H2, N)
    a2 = g(z2)                              # (H2, N)

    # Output layer
    z3 = W3 @ a2  + b3                      # (K,  N)

    # Softmax expects (N, K) so we transpose z3 first
    y_hat = softmax(z3.T)                   # (N,  K)

    # Save everything needed for backward pass
    store = {
        'X': X,
        'z1': z1, 'a1': a1,
        'z2': z2, 'a2': a2,
        'z3': z3, 'y_hat': y_hat
    }
    return y_hat, store

def backward_pass(y_oh, store, params, activation):
    """
    Compute gradients of the loss with respect to all weights and biases.

    We work right to left: output layer > layer 2 > layer 1.

    Returns:
        grads — dict with dW1,db1, dW2,db2, dW3,db3
    """
    N = y_oh.shape[0]
    X = store['X']
    z1, a1 = store['z1'], store['a1']
    z2, a2 = store['z2'], store['a2']
    y_hat = store['y_hat']
    W2, W3 = params['W2'], params['W3']

    # Output Layer
    # shape: (N, K)
    delta3 = (y_hat - y_oh) / N                          # (N, K)

    dW3 = (delta3.T @ a2.T)                              # (K,  H2)
    db3 = delta3.sum(axis=0, keepdims=True).T            # (K,  1)

    # 2nd Hidden Layer
    # Get derivate of loss w.r.t. a^2 by sending error back through W^3
    dA2 = W3.T @ delta3.T                          # (H2, N)

    if activation == 'sigmoid':
        delta2 = dA2 * sigmoid_derivative(a2)      # (H2, N)
    else:
        delta2 = dA2 * relu_derivative(z2)         # (H2, N)

    dW2 = (delta2 @ a1.T)                          # (H2, H1)
    db2 = delta2.sum(axis=1, keepdims=True)        # (H2, 1)

    # Layer 1
    # Get derivative of loss w.r.t. a^1 by sending error back through W^2
    dA1 = W2.T @ delta2                            # (H1, N)

    if activation == 'sigmoid':
        delta1 = dA1 * sigmoid_derivative(a1)      # (H1, N)
    else:
        delta1 = dA1 * relu_derivative(z1)         # (H1, N)

    dW1 = (delta1 @ X)                             # (H1, d)
    db1 = delta1.sum(axis=1, keepdims=True)        # (H1, 1)

    # Store gradients in a dict to return
    grads = {
        'dW1': dW1, 'db1': db1,
        'dW2': dW2, 'db2': db2,
        'dW3': dW3, 'db3': db3
    }
    return grads
