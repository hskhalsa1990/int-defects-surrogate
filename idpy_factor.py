"""idpy_factor - interaction factor IF = K_pair / K_single along the crack front."""
import csv
import numpy as np


def interaction_factor(k_single, k_pair):
    k_single = np.asarray(k_single, float)
    k_pair = np.asarray(k_pair, float)
    if k_single.shape != k_pair.shape:
        raise ValueError("K arrays must have the same length")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k_single != 0, k_pair / k_single, np.nan)


def summary(pos, if_vals):
    if_vals = np.asarray(if_vals, float)
    i = int(np.nanargmax(if_vals))
    return {"IF_max": float(if_vals[i]), "pos_at_max": float(pos[i]),
            "IF_min": float(np.nanmin(if_vals)), "IF_mean": float(np.nanmean(if_vals))}


def read_csv(path):
    """CSV columns: position, K_single, K_pair (header row optional)."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            try:
                rows.append([float(x) for x in r[:3]])
            except ValueError:
                continue
    a = np.array(rows)
    if a.shape[1] < 3 or len(a) == 0:
        raise ValueError("need 3 numeric columns: position, K_single, K_pair")
    return a[:, 0], a[:, 1], a[:, 2]
