import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot_results(hist_sig, hist_relu, save_path_prefix='results'):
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
        'Training for 700 Iterations',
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
    acc_path = f"{save_path_prefix}_part-b(a).png"
    plt.savefig(acc_path, dpi=150, bbox_inches='tight')
    plt.close(fig_acc)
    print(f"\n  Plot saved: {acc_path}")

    # --- Gradient Magnitude Figure ---
    fig_grad, axes_grad = plt.subplots(2, 1, figsize=(8, 10))
    fig_grad.suptitle(
        'AI600 Assignment 1 — Part B: Two-Layer MLP from Scratch\n'
        'Sigmoid vs ReLU Activation Functions\n'
        'Training for 700 Iterations',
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
    grad_path = f"{save_path_prefix}_part-b(b).png"
    plt.savefig(grad_path, dpi=150, bbox_inches='tight')
    plt.close(fig_grad)
    print(f"\n  Plot saved: {grad_path}")
