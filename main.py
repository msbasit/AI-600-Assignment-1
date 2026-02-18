from plot import plot_results
from featureattribution import compute_feature_attribution, plot_feature_attribution, print_attribution_table
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from activation import sigmoid, sigmoid_derivative, relu, relu_derivative, softmax
from neuron import forward_pass, backward_pass
from preprocess import preprocess_and_split
import os

def load_data(filepath, printInfo=True):
    """
    Load CSV into a pandas DataFrame.
    Returns the raw dataframe.
    """
    df = pd.read_csv(filepath)
    if printInfo:
        print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Columns: {list(df.columns)}")
    return df


def to_one_hot(y, K):
    """
    One Hot Encoding function to convert integer labels to one-hot vectors for cross-entropy loss
    """
    N  = len(y)
    oh = np.zeros((N, K), dtype=np.float32)
    oh[np.arange(N), y] = 1.0
    return oh                            # (N, K)


def cross_entropy_loss(y_hat, y_oh):
    """
    Cross-entropy loss function for multi-class classification
    """
    N   = y_hat.shape[0]
    eps = 1e-12
    return -np.sum(y_oh * np.log(y_hat + eps)) / N

from neuron import initialize_weights, update_weights

def compute_accuracy(y_hat, y_true):
    """
    Compute accuracy by comparing predicted class (argmax of y_hat) to true labels
    Predicted class = index of highest probability in y_hat.
    Accuracy = fraction of correct predictions.
    """
    predictions = np.argmax(y_hat, axis=1)
    return np.mean(predictions == y_true)

def train(X_train, y_train, X_val, y_val, H1, H2, K, activation, lr, n_iters):
    """
    Full training loop that combines forward pass, loss computation, backward pass, and weight updates.
    Complete training loop:
        For each iteration:
            1. Forward pass  -> get predictions
            2. Compute loss  -> measure error
            3. Backward pass -> compute gradients
            4. Update weights -> reduce error

    Returns:
        params  — trained weights
        history — dict tracking loss/accuracy/gradient magnitudes
    """
    d    = X_train.shape[1]
    y_oh = to_one_hot(y_train, K)
    params = initialize_weights(d, H1, H2, K, activation)
    history = {
        'train_loss'  : [],
        'val_loss'    : [],
        'train_acc'   : [],
        'val_acc'     : [],
        'grad_mag_L1' : [],
        'grad_mag_L2' : [],
        'dw1': [], 'dw2': [], 'dw3': [],
        'db1': [], 'db2': [], 'db3': []
    }
    for it in range(1, n_iters + 1):
        y_hat, store = forward_pass(X_train, params, activation)
        loss = cross_entropy_loss(y_hat, y_oh)
        acc_train = compute_accuracy(y_hat, y_train)

        grads = backward_pass(y_oh, store, params, activation)
        params = update_weights(params, grads, lr)

        y_hat_val, _ = forward_pass(X_val, params, activation)
        y_oh_val     = to_one_hot(y_val, K)

        loss_val     = cross_entropy_loss(y_hat_val, y_oh_val)
        acc_val      = compute_accuracy(y_hat_val, y_val)

        history['grad_mag_L1'].append(float(np.mean(np.abs(grads['dW1']))))
        history['grad_mag_L2'].append(float(np.mean(np.abs(grads['dW2']))))

        history['train_loss'].append(float(loss))
        history['val_loss'].append(float(loss_val))
        
        history['train_acc'].append(float(acc_train))
        history['val_acc'].append(float(acc_val))
        
        history['dw1'].append(float(np.mean(np.abs(grads['dW1']))))
        history['dw2'].append(float(np.mean(np.abs(grads['dW2']))))
        history['dw3'].append(float(np.mean(np.abs(grads['dW3']))))
        
        history['db1'].append(float(np.mean(np.abs(grads['db1']))))
        history['db2'].append(float(np.mean(np.abs(grads['db2']))))
        history['db3'].append(float(np.mean(np.abs(grads['db3']))))
        
        # Print progress every 10%%
        if n_iters >= 10 and (it % (n_iters // 10) == 0 or it == 1):
            print(f"    Training progress: {it}/{n_iters} ({100*it//n_iters}%)")
    print("    Training complete.")
    return params, history

def test(norm_params, params_sig, params_relu, K):
    """
    Evaluate models on test set and return test metrics for summary.
    """
    print("\n[3] Evaluating on test set...")
    df_test = load_data('test.csv', False)

    X_test, y_test = preprocess_and_split(df_test, norm_params=norm_params, is_test=True)
    
    y_hat_sig, _ = forward_pass(X_test, params_sig, 'sigmoid')
    y_hat_relu, _ = forward_pass(X_test, params_relu, 'relu')
    
    y_oh_test = to_one_hot(y_test, K)
    
    acc_sig = compute_accuracy(y_hat_sig, y_test)
    acc_relu = compute_accuracy(y_hat_relu, y_test)
    
    test_loss_sig = cross_entropy_loss(y_hat_sig, y_oh_test)
    test_loss_relu = cross_entropy_loss(y_hat_relu, y_oh_test)
    return acc_sig, acc_relu, test_loss_sig, test_loss_relu

def main():
    """
    Entry point for running the full MLP workflow:
    1. Loads data
    2. Preprocesses and splits into train/val
    3. Trains with both sigmoid and relu activations
    4. Evaluates on test set
    5. Prints summary
    """
    np.random.seed(2026)

    print("=" * 70)
    print("  AI600 Assignment 1 — Part B: Two-Layer MLP (NumPy + Pandas)")
    print("  Modularized Version")
    print("=" * 70)
    
    print("\n[1] Loading data...")
    df_train = load_data('train.csv')
    print("\n[2] Preprocessing with correct train/val split...")
    
    X_train, y_train, X_val, y_val, norm_params = preprocess_and_split(df_train, val_ratio=0.2)
    d  = X_train.shape[1]
    H1 = 12
    H2 = 8
    K  = 4
    
    print("\nTraining on Sigmoid Activation (700 iterations)")
    params_sig, hist_sig = train(X_train, y_train, X_val, y_val, H1, H2, K, 'sigmoid', 0.5, 700)
    
    print("\nTraining on ReLU Activation (700 iterations)")
    params_relu, hist_relu = train(X_train, y_train, X_val, y_val, H1, H2, K, 'relu', 0.05, 700)

    # Plot training/validation accuracy and gradient magnitudes
    plot_results(hist_sig, hist_relu, save_path_prefix='results')
    acc_sig, acc_relu, test_loss_sig, test_loss_relu = test(norm_params, params_sig, params_relu, K)

    # Feature Attribution Analysis (Part C)
    feature_names = norm_params['feature_cols']

    print("\n[5] Feature Attribution Analysis (Aggarwal 2.8)")
    
    importance_sig, ranked_sig = compute_feature_attribution(X_train, y_train, params_sig, 'sigmoid', feature_names)
    importance_relu, ranked_relu = compute_feature_attribution(X_train, y_train, params_relu, 'relu', feature_names)
    
    print_attribution_table(importance_sig, ranked_sig, feature_names, title="Sigmoid Feature Importances")
    print_attribution_table(importance_relu, ranked_relu, feature_names, title="ReLU Feature Importances")
    
    plot_feature_attribution(importance_sig, importance_relu, ranked_sig, ranked_relu, feature_names, save_path='part-c.png')
    
    print("\n[4] Summary of Results:")
    print("======================")
    print(f"{'Activation':<10} {'Train Acc':>10} {'Val Acc':>10} {'Test Acc':>10}  {'Train Loss':>12} {'Val Loss':>10} {'Test Loss':>10}")
    print(f"{'-'*10:<10} {'-'*10:>10} {'-'*10:>10} {'-'*10:>10}  {'-'*12:>12} {'-'*10:>10} {'-'*10:>10}")
    print(f"{'Sigmoid':<10} {hist_sig['train_acc'][-1]:>10.4f} {hist_sig['val_acc'][-1]:>10.4f} {acc_sig:>10.4f}  {hist_sig['train_loss'][-1]:>12.4f} {hist_sig['val_loss'][-1]:>10.4f} {test_loss_sig:>10.4f}")
    print(f"{'ReLU':<10} {hist_relu['train_acc'][-1]:>10.4f} {hist_relu['val_acc'][-1]:>10.4f} {acc_relu:>10.4f}  {hist_relu['train_loss'][-1]:>12.4f} {hist_relu['val_loss'][-1]:>10.4f} {test_loss_relu:>10.4f}")
    print(f"\nGradient Magnitudes at final iteration:")
    print(f"{'Activation':<10} {'Layer 1':>12} {'Layer 2':>12} {'Ratio L2/L1':>12}")
    print(f"{'-'*10:<10} {'-'*12:>12} {'-'*12:>12} {'-'*12:>12}")
    
    for name, hist in [('Sigmoid', hist_sig), ('ReLU', hist_relu)]:
        l1    = hist['grad_mag_L1'][-1]
        l2    = hist['grad_mag_L2'][-1]
        ratio = l2 / l1 if l1 > 1e-12 else float('inf')
        print(f"{name:<10} {l1:>12.6f} {l2:>12.6f} {ratio:>10f}")
    
    print("\nDone.")

if __name__ == '__main__':
    main()
