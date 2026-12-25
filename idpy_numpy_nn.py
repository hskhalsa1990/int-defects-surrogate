"""Small NumPy-only regression network (swish layers, Huber loss, Adam, early stopping)."""
import numpy as np


def _forward(w, x):
    acts, pre = [x], []
    for W, b in w[:-1]:
        z = acts[-1] @ W + b
        pre.append(z)
        acts.append(z / (1 + np.exp(-np.clip(z, -50, 50))))
    W, b = w[-1]
    return (acts[-1] @ W + b).ravel(), acts, pre


def _grads(w, x, y, delta):
    out, acts, pre = _forward(w, x)
    g = (np.clip(out - y, -delta, delta) / len(y))[:, None]
    grads = [None] * len(w)
    for i in range(len(w) - 1, -1, -1):
        grads[i] = (acts[i].T @ g, g.sum(0))
        if i:
            sig = 1 / (1 + np.exp(-np.clip(pre[i - 1], -50, 50)))
            g = (g @ w[i][0].T) * (sig + pre[i - 1] * sig * (1 - sig))
    return grads


def _huber(err, delta):
    a = np.abs(err)
    return float(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta)).mean())


def fit(x, y, x_val, y_val, hidden=(64, 64, 64), epochs=2000, batch=64, lr=3e-3,
        patience=150, delta=0.05, seed=0):
    rng = np.random.default_rng(seed)
    x, y, x_val, y_val = (np.asarray(a, float) for a in (x, y, x_val, y_val))
    mean, std, y0 = x.mean(0), x.std(0), y.mean()
    std[std == 0] = 1
    x, x_val, y, y_val = (x - mean) / std, (x_val - mean) / std, y - y0, y_val - y0
    sizes = (x.shape[1], *hidden, 1)
    w = [(rng.normal(0, 1 / np.sqrt(m), (m, n)), np.zeros(n)) for m, n in zip(sizes, sizes[1:])]
    params = [p for layer in w for p in layer]
    m1, m2 = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    best, best_w, wait, t = np.inf, None, 0, 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            j = order[s:s + batch]
            t += 1
            flat = [g for layer in _grads(w, x[j], y[j], delta) for g in layer]
            for p, g, a, v in zip(params, flat, m1, m2):
                a += 0.1 * (g - a)
                v += 0.001 * (g * g - v)
                p -= lr * (a / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        loss = _huber(_forward(w, x_val)[0] - y_val, delta)
        if loss < best:
            best, best_w, wait = loss, [(W.copy(), b.copy()) for W, b in w], 0
        else:
            wait += 1
            if wait >= patience:
                break
    return {"w": best_w, "mean": mean, "std": std, "y0": y0}


def predict(net, x):
    return _forward(net["w"], (np.asarray(x, float) - net["mean"]) / net["std"])[0] + net["y0"]


def save(net, path):
    arrays = {f"{k}{i}": a for i, layer in enumerate(net["w"]) for k, a in zip("Wb", layer)}
    np.savez(path, mean=net["mean"], std=net["std"], y0=net["y0"], **arrays)


def load(path):
    with np.load(path) as f:
        n = sum(k.startswith("W") for k in f.files)
        return {"w": [(f[f"W{i}"], f[f"b{i}"]) for i in range(n)],
                "mean": f["mean"], "std": f["std"], "y0": float(f["y0"])}
