"""
=============================================================
AI600 – Deep Learning  |  Assignment 1  |  Question 1 Part B
Two-Layer MLP from Scratch — NumPy + Pandas
Roll No: 25280025 / Name: Muhammad Sami Ul Basit
=============================================================

Network architecture:
    Input (d=12) → Hidden Layer 1 (H1=12) → Hidden Layer 2 (H2=8) → Output (K=4)

Experiments:
    1. Sigmoid activation  — lr=0.5,  300 iterations
    2. ReLU   activation   — lr=0.05, 300 iterations

REMARKS: 
    - Normalization statistics are computed ONLY from the training split
      (not from the full dataset) to prevent data leakage into validation.
    - Sigmoid and Software functions are implemented in a numerically stable way to avoid overflow.
    - Gradient magnitudes (mean absolute value of δ) are tracked for both layers to analyze vanishing gradients.
    - Final results include training and validation accuracy/loss, as well as plots comparing sigmoid vs ReLU performance and gradient magnitudes.
    - Training runs for 300 iterations to allow for a faster demonstration of convergence for both activations.

"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Invoking arbitrary seed for reproducibility — ensures same random splits and weight initialization each run
np.random.seed(2026)

# Loading data from CSV file into a pandas DataFrame
def load_data(filepath):
    """
    Load CSV into a pandas DataFrame.
    Returns the raw dataframe.
    """
    df = pd.read_csv(filepath)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    return df

# Applying preprocessing steps and splitting into train/validation sets.
def preprocess_and_split(df, val_ratio=0.2, norm_params=None, is_test=False):
    """

    Parameters Explained:
    df: Dataframe (train or test)
    val_ratio: fraction of data to use for validation (only for training)
    norm_params: normalization parameters (calculated from training set, used for test set)
    is_test: if True, do not split into train/val, just preprocess and return X,y
    
    For TRAINING data (norm_params=None):
        1. Mark missing values
        2. Split into train/val BEFORE computing any statistics
        3. Compute normalization stats from TRAINING SPLIT ONLY
        4. Apply those stats to both train and val
    
    For TEST data (norm_params provided):
        1. Use the provided norm_params from training
        2. No splitting needed
    
    Why this matters:
        Computing stats from the full dataset before splitting means
        the validation set "leaks" information into the preprocessing,
        making validation accuracy an overly optimistic estimate.
    
    Returns:
        If training: X_train, y_train, X_val, y_val, norm_params
        If test:     X_test, y_test
    """
    
    CATEGORICAL = ['neighbourhood_group', 'room_type']
    NUMERIC     = ['minimum_nights', 'amenity_score',
                   'number_of_reviews', 'availability_365']
    TARGET      = 'price_class'
    
    df = df.copy()
    
    # 1. Mark Missing Values (same for train and test)
    for col in CATEGORICAL:
        df[col] = df[col].replace('', pd.NA)
    
    # 2. Split data before applying any fixation to prevent leakage
    if not is_test and norm_params is None:
        # Training mode: split first
        N   = len(df)
        idx = np.random.permutation(N)
        split_point = int((1 - val_ratio) * N)
        
        df_train = df.iloc[idx[:split_point]].reset_index(drop=True)
        df_val   = df.iloc[idx[split_point:]].reset_index(drop=True)
        
        print(f"\nSplit before computing stats:")
        print(f"  Train: {len(df_train)} samples")
        print(f"  Val:   {len(df_val)} samples")
        
        # 3. Compute normalization parameters from TRAINING SPLIT ONLY
        norm_params = {}
        
        # Mode for categoricals (from TRAINING only)
        for col in CATEGORICAL:
            train_vals = df_train[col].dropna()
            if len(train_vals) > 0:
                mode_val = train_vals.mode()[0]
            else:
                mode_val = ''  # fallback
            norm_params[f'{col}_mode'] = mode_val
        
        # Median, min, max for numerics (from TRAINING only)
        for col in NUMERIC:
            norm_params[f'{col}_median'] = df_train[col].median()
            norm_params[f'{col}_min']    = df_train[col].min()
            norm_params[f'{col}_max']    = df_train[col].max()
        
        print(f"\nNormalization statistics computed from training set only:")
        for col in NUMERIC:
            print(f"  {col:<20} min={norm_params[f'{col}_min']:>8.2f}  "
                  f"max={norm_params[f'{col}_max']:>8.2f}  "
                  f"median={norm_params[f'{col}_median']:>8.2f}")

        # Fit scaler on TRAINING data only
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(df_train[NUMERIC])           # ← fit on train only
        norm_params['scaler'] = scaler          # ← store it          
        
        # Step 4: Apply normalization to both train and val using TRAINING stats
        X_train, y_train = _apply_preprocessing(df_train, norm_params, CATEGORICAL, NUMERIC, TARGET)
        X_val,   y_val   = _apply_preprocessing(df_val,   norm_params, CATEGORICAL, NUMERIC, TARGET)
        
        return X_train, y_train, X_val, y_val, norm_params
    
    else:
        # Test mode: just apply stats
        X, y = _apply_preprocessing(df, norm_params, CATEGORICAL, NUMERIC, TARGET)
        return X, y


def _apply_preprocessing(df, norm_params, CATEGORICAL, NUMERIC, TARGET):
    """
    Helper function that applies preprocessing using provided normalization parameters.
    This is called on both train and val splits (or test data).
    """
    df = df.copy()
    
    # 1. Fill missing values using normalization parameters (mode for categoricals, median for numerics)
    for col in CATEGORICAL:
        df[col] = df[col].fillna(norm_params[f'{col}_mode'])
    
    for col in NUMERIC:
        df[col] = df[col].fillna(norm_params[f'{col}_median'])
    
    # 2. Adding one hot encoding for categorical variables (after filling missing values)
    df = pd.get_dummies(df, columns=CATEGORICAL)
    
    # 3. Get all hot encoded columns (those that start with the categorical column names and have _{value} suffix)
    hot_encoded_cols = [c for c in df.columns 
                if any(c.startswith(cat + '_') for cat in CATEGORICAL)]
    
    # # 4. Fill missing hot encoded columns with 0 (if any category value was missing in this split)
    if 'hot_encoded_cols' in norm_params:
        for col in norm_params['hot_encoded_cols']:
            if col not in df.columns:
                df[col] = 0
        hot_encoded_cols = norm_params['hot_encoded_cols']
    else:
        # First time (training) — store these column names
        norm_params['hot_encoded_cols'] = hot_encoded_cols
    
    # 5. Applying MinMax normalization using norm_params from training split only
    scaler = norm_params['scaler']
    df[NUMERIC] = scaler.transform(df[NUMERIC])
    
    # 6. Combine hot encoded columns and numeric columns for final feature set
    feature_cols = hot_encoded_cols + NUMERIC
    norm_params['feature_cols'] = feature_cols
    
    X = df[feature_cols].values.astype(np.float32)
    y = df[TARGET].values.astype(int)
    
    return X, y

# One Hot Encoding function to convert integer labels to one-hot vectors for cross-entropy loss
def to_one_hot(y, K):
    """
    Convert integer labels to one-hot vectors.
    e.g. y=2, K=4  →  [0, 0, 1, 0]

    Used because cross-entropy loss needs one-hot targets.
    """
    N  = len(y)
    oh = np.zeros((N, K), dtype=np.float32)
    oh[np.arange(N), y] = 1.0
    return oh                            # (N, K)

# Activation functions and their derivatives for forward pass and backward pass
def sigmoid(z):
    """
    g(z) = 1 / (1 + e^(-z))

    Squashes any value into (0, 1).
    Written in a numerically stable way to avoid overflow.
    """
    
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z))
    )

def sigmoid_derivative(a):
    """
    g'(z) = σ(z) · (1 - σ(z))

    Takes a = sigmoid(z) as input (already computed in forward pass).
    Maximum value is 0.25 — this is why gradients vanish with sigmoid.
    """
    return a * (1.0 - a)

def relu(z):
    """
    g(z) = max(0, z)

    Passes positive values through unchanged, zeros out negatives.
    """
    return np.maximum(0.0, z)

def relu_derivative(z):
    """
    g'(z) = 1 if z > 0
            0 if z ≤ 0

    Takes z (pre-activation) as input.
    Either passes gradient through completely (1) or kills it (0).
    This is why ReLU does not suffer from vanishing gradients.
    """
    return (z > 0).astype(np.float32)

def softmax(z):
    """
    softmax(z)_k = e^z_k / Σ e^z_j

    Converts raw scores into probabilities that sum to 1.
    z is shifted by its max for numerical stability (same result, no overflow).

    Input:  z  shape (N, K)
    Output: shape (N, K)  — each row sums to 1
    """
    z_shift = z - z.max(axis=1, keepdims=True)
    exp_z   = np.exp(z_shift)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


# Cross-entropy loss function for multi-class classification
def cross_entropy_loss(y_hat, y_oh):
    """
    L = - (1/N) Σ Σ y_k · log(ŷ_k)

    Since y is one-hot, only the log of the true class probability matters.
    The 1e-12 prevents log(0) which would be -infinity.

    y_hat: (N, K) predicted probabilities
    y_oh:  (N, K) one-hot true labels
    """
    N   = y_hat.shape[0]
    eps = 1e-12
    return -np.sum(y_oh * np.log(y_hat + eps)) / N


# Weight initialization function using He or Xavier initialization depending on activation function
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
            scale = np.sqrt(2.0 / fan_in)                    # He
        else:
            scale = np.sqrt(2.0 / (fan_in + fan_out))        # Xavier

        params[f'W{l}'] = (np.random.randn(fan_out, fan_in)
                           .astype(np.float32) * scale)
        params[f'b{l}'] = np.zeros((fan_out, 1), dtype=np.float32)

    return params


# ─────────────────────────────────────────────────────────────
# SECTION 8 — FORWARD PASS
# ─────────────────────────────────────────────────────────────

def forward_pass(X, params, activation):
    """
    Propagate input X through all three layers.

    X shape:     (N, d)
    X.T shape:   (d, N)   ← we transpose so matrix multiply works

    Returns:
        y_hat — predicted probabilities (N, K)
        store — all intermediate values needed for backprop
    """
    g = sigmoid if activation == 'sigmoid' else relu

    W1, b1 = params['W1'], params['b1']
    W2, b2 = params['W2'], params['b2']
    W3, b3 = params['W3'], params['b3']

    # Layer 1
    z1 = W1 @ X.T + b1                      # (H1, N)
    a1 = g(z1)                              # (H1, N)

    # Layer 2
    z2 = W2 @ a1  + b2                       # (H2, N)
    a2 = g(z2)                               # (H2, N)

    # Output layer
    z3 = W3 @ a2  + b3                       # (K,  N)

    # Softmax expects (N, K) so we transpose z3 first
    y_hat = softmax(z3.T)                    # (N,  K)

    # Save everything needed for backward pass
    store = {
        'X' : X,
        'z1': z1, 'a1': a1,
        'z2': z2, 'a2': a2,
        'z3': z3, 'y_hat': y_hat
    }

    return y_hat, store


# ─────────────────────────────────────────────────────────────
# SECTION 9 — BACKWARD PASS
# ─────────────────────────────────────────────────────────────

def backward_pass(y_oh, store, params, activation):
    """
    Compute gradients of the loss with respect to all weights and biases.

    We work right to left: output layer -> layer 2 -> layer 1.

    Returns:
        grads — dict with dW1,db1, dW2,db2, dW3,db3
                and delta1,delta2 (for gradient magnitude analysis)
    """
    N     = y_oh.shape[0]
    X     = store['X']
    z1, a1 = store['z1'], store['a1']
    z2, a2 = store['z2'], store['a2']
    y_hat  = store['y_hat']

    W2, W3 = params['W2'], params['W3']

    # ── Output layer ──────────────────────────────────────────
    # δ³ = ŷ - y
    # This is the beautiful combined gradient of softmax + cross-entropy.
    # It says: for each class, how much did we over/under predict?
    # shape: (N, K)
    delta3 = y_hat - y_oh                          # (N, K)

    # ∂L/∂W³ = δ³ᵀ · a²ᵀ / N
    # delta3.T:(K,N)  a2.T:(N,H2) → dW3:(K,H2)  same shape as W3 ✓
    dW3 = (delta3.T @ a2.T) / N                    # (K,  H2)
    db3 = delta3.sum(axis=0, keepdims=True).T / N  # (K,  1)

    # ── Layer 2 ───────────────────────────────────────────────
    # Step 1: send error back through W³
    # ∂L/∂a² = W³ᵀ · δ³ᵀ
    # W3.T:(H2,K)  delta3.T:(K,N) → dA2:(H2,N)
    dA2 = W3.T @ delta3.T                          # (H2, N)

    # Step 2: send error back through activation g
    # δ² = ∂L/∂a² ⊙ g'(z²)
    # ⊙ means elementwise multiply
    if activation == 'sigmoid':
        delta2 = dA2 * sigmoid_derivative(a2)      # (H2, N)
    else:
        delta2 = dA2 * relu_derivative(z2)         # (H2, N)

    # ∂L/∂W² = δ² · a¹ᵀ / N
    # delta2:(H2,N)  a1.T:(N,H1) → dW2:(H2,H1) same shape as W2 ✓
    dW2 = (delta2 @ a1.T) / N                      # (H2, H1)
    db2 = delta2.sum(axis=1, keepdims=True) / N    # (H2, 1)

    # ── Layer 1 ───────────────────────────────────────────────
    # Step 1: send error back through W²
    # ∂L/∂a¹ = W²ᵀ · δ²
    # W2.T:(H1,H2)  delta2:(H2,N) → dA1:(H1,N)
    dA1 = W2.T @ delta2                            # (H1, N)

    # Step 2: send error back through activation g
    # δ¹ = ∂L/∂a¹ ⊙ g'(z¹)
    if activation == 'sigmoid':
        delta1 = dA1 * sigmoid_derivative(a1)      # (H1, N)
    else:
        delta1 = dA1 * relu_derivative(z1)         # (H1, N)

    # ∂L/∂W¹ = δ¹ · Xᵀ / N
    # delta1:(H1,N)  X:(N,d) → dW1:(H1,d) same shape as W1 ✓
    dW1 = (delta1 @ X) / N                         # (H1, d)
    db1 = delta1.sum(axis=1, keepdims=True) / N    # (H1, 1)

    grads = {
        'dW1': dW1, 'db1': db1,
        'dW2': dW2, 'db2': db2,
        'dW3': dW3, 'db3': db3,
        'delta1': delta1,           # saved for gradient magnitude analysis
        'delta2': delta2,
    }

    return grads


# Update weights using the calculated gradients and learning rate
def update_weights(params, grads, lr):
    """
    Move every weight one small step in the direction that reduces loss.

    """
    for l in range(1, 4):
        params[f'W{l}'] -= lr * grads[f'dW{l}']
        params[f'b{l}'] -= lr * grads[f'db{l}']
    return params

# Compute accuracy by comparing predicted class (argmax of y_hat) to true labels
def compute_accuracy(y_hat, y_true):
    """
    Predicted class = index of highest probability in y_hat.
    Accuracy = fraction of correct predictions.
    """
    predictions = np.argmax(y_hat, axis=1)        # (N,)
    return np.mean(predictions == y_true)


# Full training loop that combines forward pass, loss computation, backward pass, and weight updates.
def train(X_train, y_train, X_val, y_val, H1, H2, K, activation, lr, n_iters):
    """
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
    y_oh = to_one_hot(y_train, K)                 # one-hot labels (N, K)

    # Initialize all weights
    params = initialize_weights(d, H1, H2, K, activation)

    # Storage for tracking progress
    history = {
        'train_loss'  : [],
        'val_loss'    : [],
        'train_acc'   : [],
        'val_acc'     : [],
        'grad_mag_L1' : [],    # gradient magnitude at layer 1
        'grad_mag_L2' : [],    # gradient magnitude at layer 2
    }

    print(f"\n  {'Iter':>6}  {'Train Loss':>12}  {'Train Acc':>10}"
          f"  {'Val Loss':>10}  {'Val Acc':>8}")
    print(f"  {'─'*6}  {'─'*12}  {'─'*10}  {'─'*10}  {'─'*8}")

    for it in range(1, n_iters + 1):

        # Forward pass
        y_hat, store = forward_pass(X_train, params, activation)

        # Entropy loss
        loss = cross_entropy_loss(y_hat, y_oh)

        # Backward pass
        grads = backward_pass(y_oh, store, params, activation)

        # Update weights based on the calculated grads via backprop and learning rate
        params = update_weights(params, grads, lr)

        # Track training and validation loss/accuracy at this iteration
        acc_train = compute_accuracy(y_hat, y_train)

        y_hat_val, _ = forward_pass(X_val, params, activation)
        y_oh_val     = to_one_hot(y_val, K)
        loss_val     = cross_entropy_loss(y_hat_val, y_oh_val)
        acc_val      = compute_accuracy(y_hat_val, y_val)

        # Gradient magnitudes — mean absolute value of dW for each layer
        history['grad_mag_L1'].append(float(np.mean(np.abs(grads['dW1']))))
        history['grad_mag_L2'].append(float(np.mean(np.abs(grads['dW2']))))

        history['train_loss'].append(float(loss))
        history['val_loss'].append(float(loss_val))
        history['train_acc'].append(float(acc_train))
        history['val_acc'].append(float(acc_val))

        if it % 50 == 0 or it == 1:
            print(f"  {it:>6}  {loss:>12.4f}  {acc_train:>10.4f}"
                  f"  {loss_val:>10.4f}  {acc_val:>8.4f}")

    return params, history


# Plotting results
def plot_results(hist_sig, hist_relu, save_path='Part-b1.png'):
    """
    Four panel figure:
        Top row:    Training & Validation Accuracy — Sigmoid vs ReLU
        Bottom row: Gradient Magnitudes Layer 1 vs Layer 2 — Sigmoid vs ReLU
    """
    iters = np.arange(1, len(hist_sig['train_acc']) + 1)

    # --- Accuracy Figure ---
    fig_acc, axes_acc = plt.subplots(2, 1, figsize=(8, 10))
    fig_acc.suptitle(
        'AI600 Assignment 1 — Part B: Two-Layer MLP from Scratch\n'
        'Sigmoid vs ReLU Activation Functions\n'
        'Training for 300 Iterations',
        fontsize=14, fontweight='bold'
    )
    for ax, hist, title in [
        (axes_acc[0], hist_sig,  'Sigmoid Activation — Accuracy'),
        (axes_acc[1], hist_relu, 'ReLU Activation — Accuracy'),
    ]:
        ax.plot(iters, hist['train_acc'],
                color='#2563EB', lw=2,
                label=f"Train  (final: {hist['train_acc'][-1]:.4f})")
        ax.plot(iters, hist['val_acc'],
                color='#DC2626', lw=2, linestyle='--',
                label=f"Val    (final: {hist['val_acc'][-1]:.4f})")
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Accuracy')
        ax.set_ylim(0, 1.0)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("part-b(a)", dpi=150, bbox_inches='tight')
    plt.close(fig_acc)
    print(f"\n  Plot saved: part-b(a).png")

    # --- Gradient Magnitude Figure ---
    fig_grad, axes_grad = plt.subplots(2, 1, figsize=(8, 10))
    fig_grad.suptitle(
        'AI600 Assignment 1 — Part B: Two-Layer MLP from Scratch\n'
        'Sigmoid vs ReLU Activation Functions\n'
        'Training for 300 Iterations',
        fontsize=14, fontweight='bold'
    )
    for ax, hist, title in [
        (axes_grad[0], hist_sig,  'Sigmoid — Gradient Magnitudes per Layer'),
        (axes_grad[1], hist_relu, 'ReLU — Gradient Magnitudes per Layer'),
    ]:
        ax.plot(iters, hist['grad_mag_L1'],
                color='#7C3AED', lw=2,
                label='Layer 1 (closer to input)')
        ax.plot(iters, hist['grad_mag_L2'],
                color='#059669', lw=2, linestyle='--',
                label='Layer 2 (closer to output)')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Mean |δ|')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("part-b(b)", dpi=150, bbox_inches='tight')
    plt.close(fig_grad)
    print(f"\n  Plot saved: part-b(b).png")


# Feature Attribution using Agarwal's method
def compute_feature_attribution(X, y, params, activation, feature_names):
    """
    Implements gradient-based feature attribution from Aggarwal Section 2.8.

    For each correctly classified sample, we compute how sensitive the
    winning class score o_m = z³_m is to each input feature x_i:

        ∂o_m/∂x  =  (W¹)ᵀ · δ¹

    where δ¹ is computed via a modified backward pass that starts from
    e_m (one-hot at winning class) instead of the standard (ŷ - y).

    The key difference from standard backprop:
        Standard:    δ³ = ŷ - y          (gradient of loss)
        Attribution: δ³ = e_m            (gradient of winning class score)

    Everything else — the W transposes, activation derivatives — is identical.

    Global importance per feature is the mean of |∂o_m/∂x_i| across
    all correctly classified training samples.

    Parameters:
        X            — input features   (N, d)
        y            — true labels      (N,)
        params       — trained weights dict
        activation   — 'sigmoid' or 'relu'
        feature_names — list of feature name strings, length d

    Returns:
        importance   — mean |∂o_m/∂x_i| per feature, shape (d,)
        ranked_idx   — feature indices sorted by importance descending
    """
    N = X.shape[0]
    K = params['W3'].shape[0]

    g_deriv = sigmoid_derivative if activation == 'sigmoid' else relu_derivative
    use_a   = activation == 'sigmoid'   # sigmoid derivative takes a, relu takes z

    attributions = []   # will hold one (d,) vector per correctly classified sample

    for n in range(N):
        x_n = X[n:n+1]   # shape (1, d) — keep 2D for forward_pass compatibility

        # Forward pass to get prediction and cached intermediates
        y_hat_n, store = forward_pass(x_n, params, activation)
        pred = int(np.argmax(y_hat_n, axis=1)[0])

        # Only use correctly classified samples (as per Aggarwal Section 2.8)
        if pred != y[n]:
            continue

        # Winning class one-hot vector — replaces (ŷ - y) as the starting signal
        # δ³ = e_m  where m = winning class index
        e_m = np.zeros((1, K), dtype=np.float32)
        e_m[0, pred] = 1.0

        # Modified backward pass — identical chain rule steps, different start
        # Step 1: gradient w.r.t. a²
        # ∂o_m/∂a² = (W³)ᵀ · e_mᵀ    shape: (H2, 1)
        dA2 = params['W3'].T @ e_m.T

        # Step 2: gradient w.r.t. z²  (pass through activation derivative)
        # δ² = ∂o_m/∂a² ⊙ g'(z²)
        if use_a:
            delta2 = dA2 * sigmoid_derivative(store['a2'])
        else:
            delta2 = dA2 * relu_derivative(store['z2'])

        # Step 3: gradient w.r.t. a¹
        # ∂o_m/∂a¹ = (W²)ᵀ · δ²      shape: (H1, 1)
        dA1 = params['W2'].T @ delta2

        # Step 4: gradient w.r.t. z¹  (pass through activation derivative)
        # δ¹ = ∂o_m/∂a¹ ⊙ g'(z¹)
        if use_a:
            delta1 = dA1 * sigmoid_derivative(store['a1'])
        else:
            delta1 = dA1 * relu_derivative(store['z1'])

        # Step 5: gradient w.r.t. x — one extra step beyond standard backprop
        # ∂o_m/∂x = (W¹)ᵀ · δ¹       shape: (d, 1)
        grad_x = params['W1'].T @ delta1   # (d, 1)

        attributions.append(np.abs(grad_x.flatten()))   # store |∂o_m/∂x_i|

    attributions = np.array(attributions)   # (N_correct, d)
    importance   = attributions.mean(axis=0)  # (d,) — mean across samples
    ranked_idx   = np.argsort(importance)[::-1]

    n_correct = len(attributions)
    print(f"\n  Correctly classified samples used: {n_correct} / {N} "
          f"({100*n_correct/N:.1f}%)")

    return importance, ranked_idx


def plot_feature_attribution(importance_sig, importance_relu,
                              ranked_sig, ranked_relu,
                              feature_names, save_path='part-c.png'):
    """
    Two-panel horizontal bar chart showing ranked feature importance
    for Sigmoid (left) and ReLU (right) trained networks.
    Features are sorted independently per activation so the most
    important feature appears at the top of each panel.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle(
        'AI600 Assignment 1 — Part C: Gradient-Based Feature Attribution\n'
        'Mean |∂o_m/∂x_i| over Correctly Classified Training Samples',
        fontsize=13, fontweight='bold'
    )

    colors = ['#2563EB', '#DC2626', '#059669', '#7C3AED',
              '#D97706', '#0891B2', '#BE185D', '#65A30D',
              '#9333EA', '#0D9488', '#B45309', '#374151']

    for ax, importance, ranked, title in [
        (axes[0], importance_sig,  ranked_sig,  'Sigmoid Activation'),
        (axes[1], importance_relu, ranked_relu, 'ReLU Activation'),
    ]:
        names  = [feature_names[i] for i in ranked]
        values = [importance[i]    for i in ranked]
        clrs   = [colors[i % len(colors)] for i in ranked]

        bars = ax.barh(range(len(names)), values, color=clrs,
                       edgecolor='white', linewidth=0.5)

        # Value labels on each bar
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + max(values) * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', va='center', fontsize=8)

        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()   # most important at top
        ax.set_xlabel('Mean |∂o_m / ∂x_i|')
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.grid(axis='x', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {save_path}")


def print_attribution_table(importance, ranked_idx, feature_names, title):
    """Print a clean ranked table of feature importances."""
    print(f"\n  {title}")
    print(f"  {'Rank':<6} {'Feature':<35} {'Importance':>12} {'Cum %':>8}")
    print(f"  {'─'*6} {'─'*35} {'─'*12} {'─'*8}")

    total = importance.sum()
    cumulative = 0.0
    for rank, idx in enumerate(ranked_idx, start=1):
        cumulative += importance[idx]
        print(f"  {rank:<6} {feature_names[idx]:<35} "
              f"{importance[idx]:>12.6f} "
              f"{100*cumulative/total:>7.1f}%")


# Entry Point
if __name__ == '__main__':

    print("=" * 70)
    print("  AI600 Assignment 1 — Part B: Two-Layer MLP (NumPy + Pandas)")
    print("  CORRECTED: Normalization stats computed from training split only")
    print("=" * 70)

    # Loading data
    print("\n[1] Loading data...")
    df_train = load_data('C:\\Dev\\Personal\\Study\\AI-600-Assignment-1\\train.csv')

    # Fix and Split data with correct procedure to prevent leakage
    print("\n[2] Preprocessing with correct train/val split...")
    print("    (Stats computed from training split only to prevent leakage)")
    X_train, y_train, X_val, y_val, norm_params = preprocess_and_split(
        df_train, val_ratio=0.2
    )

    print(f"\nFinal shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_val:   {X_val.shape}")

    # Arrangement of layers and total trainable parameters calculation
    d  = X_train.shape[1]     # 12 features
    H1 = 12                   # hidden layer 1 width
    H2 = 8                    # hidden layer 2 width
    K  = 4                    # price classes: 0,1,2,3

    total_params = (d*H1 + H1) + (H1*H2 + H2) + (H2*K + K)
    print(f"\n[3] Architecture: {d} → {H1} → {H2} → {K}")
    print(f"    Total trainable parameters: {total_params:,}")

    # Emitting Class Distributon in training set to check for imbalance
    classes, counts = np.unique(y_train, return_counts=True)
    print(f"\n    Class distribution in training set:")
    labels = ['Budget', 'Moderate', 'Premium', 'Luxury']
    for c, n in zip(classes, counts):
        print(f"      Class {c} ({labels[c]}): {n:>6} samples  "
              f"({100*n/len(y_train):.1f}%)")

    # Training loop for Sigmoid activation
    print("\n" + "─" * 70)
    print("  EXPERIMENT 1 — Sigmoid Activation")
    print("  Learning rate: 0.5   |   Iterations: 300")
    print("─" * 70)

    params_sig, hist_sig = train(
        X_train, y_train, X_val, y_val,
        H1=H1, H2=H2, K=K,
        activation='sigmoid',
        lr=0.5,
        n_iters=300
    )

    # Training loop for ReLU activation
    print("\n" + "─" * 70)
    print("  EXPERIMENT 2 — ReLU Activation")
    print("  Learning rate: 0.05  |   Iterations: 300")
    print("─" * 70)

    params_relu, hist_relu = train(
        X_train, y_train, X_val, y_val,
        H1=H1, H2=H2, K=K,
        activation='relu',
        lr=0.05,
        n_iters=300
    )

    # Results summary and interpretation
    print("\n" + "=" * 70)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n  {'Activation':<12} {'Train Acc':>10} {'Val Acc':>10}"
          f"  {'Train Loss':>12} {'Val Loss':>10}")
    print(f"  {'─'*12:<12} {'─'*10:>10} {'─'*10:>10}"
          f"  {'─'*12:>12} {'─'*10:>10}")

    for name, hist in [('Sigmoid', hist_sig), ('ReLU', hist_relu)]:
        print(f"  {name:<12} "
              f"{hist['train_acc'][-1]:>10.4f} "
              f"{hist['val_acc'][-1]:>10.4f}  "
              f"{hist['train_loss'][-1]:>12.4f} "
              f"{hist['val_loss'][-1]:>10.4f}")

    print(f"\n  Gradient Magnitudes at iteration 300:")
    print(f"\n  {'Activation':<12} {'|δ| Layer 1':>12} "
          f"{'|δ| Layer 2':>12} {'Ratio L2/L1':>12}")
    print(f"  {'─'*12:<12} {'─'*12:>12} {'─'*12:>12} {'─'*12:>12}")

    for name, hist in [('Sigmoid', hist_sig), ('ReLU', hist_relu)]:
        l1    = hist['grad_mag_L1'][-1]
        l2    = hist['grad_mag_L2'][-1]
        ratio = l2 / l1 if l1 > 1e-12 else float('inf')
        print(f"  {name:<12} {l1:>12.6f} {l2:>12.6f} {ratio:>12.2f}x")

    print(f"\n  Interpretation:")
    print(f"  Sigmoid: Layer 1 gradients are SMALLER than Layer 2")
    print(f"           → vanishing gradients, Layer 1 learns slowly")
    print(f"  ReLU:    Layer 1 and Layer 2 gradients are comparable")
    print(f"           → healthy gradient flow, both layers learn")

    # Plot final results for accuracy and gradient magnitudes
    print("\n[4] Generating plots...")
    plot_results(hist_sig, hist_relu,
                 save_path='results.png')

    # Gradient based feature attribution for both networks
    print("\n" + "=" * 70)
    print("  PART C — GRADIENT-BASED FEATURE ATTRIBUTION (Section 2.8)")
    print("=" * 70)

    feature_names = norm_params['feature_cols']

    print("\n── Sigmoid network attribution ──")
    importance_sig, ranked_sig = compute_feature_attribution(
        X_train, y_train, params_sig, 'sigmoid', feature_names
    )

    print("\n── ReLU network attribution ──")
    importance_relu, ranked_relu = compute_feature_attribution(
        X_train, y_train, params_relu, 'relu', feature_names
    )

    print_attribution_table(importance_sig,  ranked_sig,  feature_names,
                            'Sigmoid — Feature Importance Ranking')
    print_attribution_table(importance_relu, ranked_relu, feature_names,
                            'ReLU — Feature Importance Ranking')

    # Agreement between the two networks on top features
    top5_sig  = set(ranked_sig[:5])
    top5_relu = set(ranked_relu[:5])
    overlap   = top5_sig & top5_relu
    print(f"\n  Top-5 agreement between Sigmoid and ReLU networks:")
    print(f"  Shared features: {len(overlap)} / 5")
    if overlap:
        for idx in overlap:
            print(f"    → {feature_names[idx]}")

    print("\n[5] Generating Part C attribution plot...")
    plot_feature_attribution(
        importance_sig, importance_relu,
        ranked_sig,     ranked_relu,
        feature_names,  save_path='part-c.png'
    )

    print("\nDone.")
