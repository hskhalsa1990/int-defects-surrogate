"""idpy_plot - 2D plots (matplotlib, no display needed)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_pair(aA, cA, aB, cB, d, b, path, opposite=True):
    t = np.linspace(0, np.pi, 200)
    cx = cA + cB + d
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(cA * np.cos(t), aA * np.sin(t), label="Crack A")
    sgn = -1 if opposite else 1
    ax.plot(cx + cB * np.cos(t), b + sgn * aB * np.sin(t), label="Crack B")
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(b, color="k", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y (thickness)")
    ax.legend(); ax.set_title("Flaw pair geometry")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_factor(pos, k_single, k_pair, if_vals, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    a1.plot(pos, k_single, label="K single"); a1.plot(pos, k_pair, label="K pair")
    a1.set_ylabel("K_I"); a1.legend()
    a2.plot(pos, if_vals, "r"); a2.axhline(1, color="k", lw=0.7, ls="--")
    a2.set_ylabel("Interaction factor"); a2.set_xlabel("position along crack front")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
