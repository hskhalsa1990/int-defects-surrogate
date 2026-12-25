"""idpy_3d - 3D plots (matplotlib mplot3d). Cracks lie in the z=0 plane; plate thickness is y."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def _semi(a, c, cx, y0, sign, n=120):
    t = np.linspace(0, np.pi, n)
    return cx + c * np.cos(t), y0 + sign * a * np.sin(t)


def plot_pair_3d(aA, cA, aB, cB, d, b, path, opposite=True, elev=22, azim=-60):
    cx = cA + cB + d
    L = (cA + cB + abs(d)) * 0.8 + max(cA, cB)
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    zs = [-L * 0.4, L * 0.4]
    xs = [-1.4 * cA, cx + 1.4 * cB]
    faces = [[(xs[0], 0, z0) for z0 in (zs[0],)] ]
    box = [[(xs[0], 0, zs[0]), (xs[1], 0, zs[0]), (xs[1], 0, zs[1]), (xs[0], 0, zs[1])],
           [(xs[0], b, zs[0]), (xs[1], b, zs[0]), (xs[1], b, zs[1]), (xs[0], b, zs[1])],
           [(xs[0], 0, zs[0]), (xs[1], 0, zs[0]), (xs[1], b, zs[0]), (xs[0], b, zs[0])],
           [(xs[0], 0, zs[1]), (xs[1], 0, zs[1]), (xs[1], b, zs[1]), (xs[0], b, zs[1])]]
    ax.add_collection3d(Poly3DCollection(box, facecolors="lightgrey", edgecolors="grey", alpha=0.12))
    xa, ya = _semi(aA, cA, 0, 0, +1)
    ax.add_collection3d(Poly3DCollection([list(zip(xa, ya, np.zeros_like(xa)))], facecolors="tab:blue", alpha=0.55))
    ax.plot(xa, ya, 0, color="navy")
    xb, yb = _semi(aB, cB, cx, b if opposite else 0, -1 if opposite else +1)
    ax.add_collection3d(Poly3DCollection([list(zip(xb, yb, np.zeros_like(xb)))], facecolors="tab:orange", alpha=0.55))
    ax.plot(xb, yb, 0, color="darkred")
    ax.set_xlim(*xs); ax.set_ylim(0, b); ax.set_zlim(*zs)
    ax.set_xlabel("x"); ax.set_ylabel("y (thickness)"); ax.set_zlabel("z")
    ax.set_box_aspect((xs[1] - xs[0], max(b, 1e-9) * 2, zs[1] - zs[0]))
    ax.view_init(elev, azim); ax.set_title("Flaw pair (3D view)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_factor_3d(a, c, pos, if_vals, path, elev=25, azim=-65):
    """Crack front of one crack, height and colour = interaction factor."""
    pos = np.asarray(pos, float); v = np.asarray(if_vals, float)
    t = np.pi * (pos - pos.min()) / max(np.ptp(pos), 1e-12)
    x, y = c * np.cos(t), a * np.sin(t)
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(x, y, v, c=v, cmap="viridis", s=18)
    ax.plot(x, y, v, color="grey", lw=0.8)
    ax.plot(x, y, np.ones_like(v), color="k", lw=0.6, ls="--")
    for xi, yi, vi in zip(x[::max(len(x) // 25, 1)], y[::max(len(x) // 25, 1)], v[::max(len(x) // 25, 1)]):
        ax.plot([xi, xi], [yi, yi], [1, vi], color="lightgrey", lw=0.6)
    fig.colorbar(sc, ax=ax, shrink=0.6, label="IF")
    ax.set_xlabel("x"); ax.set_ylabel("depth y"); ax.set_zlabel("interaction factor")
    ax.view_init(elev, azim); ax.set_title("Interaction factor along crack front")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
