"""idpy_sweep - parametric sweep of flaw-pair geometries -> CSV."""
import csv
import itertools
import numpy as np
from idpy_geometry import ellipses_approach, d_from_s_over_b
from idpy_rules import CombinationRule

HEADER = ["aA", "cA", "aB", "cB", "b", "d", "s", "s_over_b", "intersect", "combine"]


def sweep(aA, cA, aB, cB, b, d_values=None, s_over_b_values=None, rule=None):
    rule = rule or CombinationRule()
    out = []
    for a1, c1, a2, c2, bb in itertools.product(aA, cA, aB, cB, b):
        ds = []
        if d_values is not None:
            ds += list(d_values)
        if s_over_b_values is not None:
            ds += [d_from_s_over_b(a1, c1, a2, c2, bb, s) for s in s_over_b_values]
        for d in ds:
            if d != d:       # NaN
                continue
            r = ellipses_approach(a1, c1, a2, c2, d, bb, n=800)
            s = 0.0 if r["intersect"] else r["s_min"]
            out.append([a1, c1, a2, c2, bb, d, s, s / bb, r["intersect"],
                        r["intersect"] or rule.combine(s, a1, c1, a2, c2)])
    return out


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEADER); w.writerows(rows)
