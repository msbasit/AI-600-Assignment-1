import numpy as np
import matplotlib.pyplot as plt
from neuron import forward_pass
from activation import sigmoid_derivative, relu_derivative

def compute_feature_attribution(X, y, params, activation, feature_names):
    """
    Implements gradient-based feature attribution from Aggarwal Section 2.8.
    For each correctly classified sample, we compute how sensitive the
    winning class score o_m = z^3_m is to each input feature x_i:

        delta_1 = g'(z^1) * (W^2)^T · [ g'(z^2) * (W^3)^T · e_m ]
        do_m/dx  =  (W^1)^T · delta_1
    
    where delta_1 is computed via a modified backward pass that starts from
    e_m (one-hot at winning class) instead of the standard (y_hat - y).

    The key difference from standard backprop:
        Standard:    delta_3 = y_hat - y  (gradient of loss)
        Attribution: delta_3 = e_m        (gradient of winning class score)

    Everything else — the W transposes, activation derivatives — is identical.
    Global importance per feature is the mean of |do_m/dx_i| across
    all correctly classified training samples.

    Parameters:
        X            — input features   (N, d)
        y            — true labels      (N,)
        params       — trained weights dict
        activation   — 'sigmoid' or 'relu'
        feature_names — list of feature name strings, length d
    Returns:
        importance   — mean |do_m/dx_i| per feature, shape (d,)
        ranked_idx   — feature indices sorted by importance descending
    """
    N = X.shape[0]
    K = params['W3'].shape[0]

    g_deriv = sigmoid_derivative if activation == 'sigmoid' else relu_derivative
    use_a   = activation == 'sigmoid'   # sigmoid derivative takes a, relu takes z
    
    attributions = []   # will hold one (d,) vector per correctly classified sample
    
    for n in range(N):
        
        x_n = X[n:n+1]   # shape (1, d)

        y_hat_n, store = forward_pass(x_n, params, activation)
        pred = int(np.argmax(y_hat_n, axis=1)[0])
        
        if pred != y[n]:
            continue
        
        e_m = np.zeros((1, K), dtype=np.float32)
        e_m[0, pred] = 1.0
        
        # Layer 3: delta3 = e_m
        dA2 = params['W3'].T @ e_m.T  # (H2, 1)
        if use_a:
            delta2 = dA2 * sigmoid_derivative(store['a2'])  # (H2, 1)
        else:
            delta2 = dA2 * relu_derivative(store['z2'])     # (H2, 1)
        
        dA1 = params['W2'].T @ delta2  # (H1, 1)
        if use_a:
            delta1 = dA1 * sigmoid_derivative(store['a1'])  # (H1, 1)
        else:
            delta1 = dA1 * relu_derivative(store['z1'])     # (H1, 1)
        
        grad_x = params['W1'].T @ delta1   # (d, 1)
        
        attributions.append(np.abs(grad_x.flatten()))   # store Abs(d(o_m)/d(x_i))

    attributions = np.array(attributions)   # (N_correct, d)
    importance   = attributions.mean(axis=0) if len(attributions) > 0 else np.zeros(X.shape[1])

    ranked_idx   = np.argsort(importance)[::-1]
    n_correct = len(attributions)
    
    print(f"\n  Correctly classified samples used: {n_correct} / {N} "
          f"({100*n_correct/N:.1f}%)")
    
    return importance, ranked_idx

def plot_feature_attribution(importance_sig, importance_relu,
                            ranked_sig, ranked_relu,
                            feature_names, save_path='q1-part-c.png'):
    """
    Two-panel horizontal bar chart showing ranked feature importance
    for Sigmoid (left) and ReLU (right) trained networks.
    Features are sorted independently per activation so the most
    important feature appears at the top of each panel.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle(
        'AI600 Assignment 1 — Part C: Gradient-Based Feature Attribution\n'
        'Mean |do_m/dx_i| over Correctly Classified Training Samples',
        fontsize=13, fontweight='bold'
    )

    colors = ['#2563EB', '#DC2626', '#059669', '#7C3AED',
              '#D97706', '#0891B2', '#BE185D', '#65A30D',
              '#9333EA', '#0D9488', '#B45309', '#374151']

    for ax, importance, ranked, title in [
        (axes[0], importance_sig,  ranked_sig,  'Sigmoid Activation'),
        (axes[1], importance_relu, ranked_relu, 'ReLU Activation'),
    ]:
        
        safe_ranked = [i for i in ranked if 0 <= i < len(feature_names) and 0 <= i < len(importance)]
        names  = [feature_names[i] for i in safe_ranked]
        values = [importance[i]    for i in safe_ranked]
        clrs   = [colors[i % len(colors)] for i in safe_ranked]
        bars = ax.barh(range(len(names)), values, color=clrs,
                       edgecolor='white', linewidth=0.5)
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + (max(values) * 0.01 if len(values) > 0 else 0),
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', va='center', fontsize=8)
        
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        
        ax.invert_yaxis()   # most important at top
        ax.set_xlabel('Mean |∂o_m/∂x_i|')
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.grid(axis='x', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Plot saved: {save_path}")

def print_attribution_table(importance, ranked_idx, feature_names, title):
    """Print a clean ranked table of feature importances."""
    print(f"\n{title}")
    print(f"{'Rank':<5} {'Feature':<20} {'Importance':>12}")
    print(f"{'-'*5} {'-'*20} {'-'*12}")
    n_feat = min(len(feature_names), len(importance), len(ranked_idx))
    for i, idx in enumerate(ranked_idx[:n_feat]):
        if idx < len(feature_names) and idx < len(importance):
            print(f"{i+1:<5} {feature_names[idx]:<20} {importance[idx]:>12.6f}")
        else:
            print(f"{i+1:<5} [Index {idx} OOB]         [N/A]")
