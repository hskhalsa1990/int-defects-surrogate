"""idpy_geometry - ellipse closest-approach geometry (pure Python port of
calc_ellipses_approach.m and int_defects_d_from_sOverb.m).

Ellipse A is centred at (0, 0), Ellipse B at (rA2 + rB2 + d, b).
rX1 = semi-axis in y (depth), rX2 = semi-axis in x (half-length).
d = gap in x between ellipse ends (negative = overhang), b = y offset of centres.
"""
import numpy as np


def _pts(r1, r2, cx, cy, n):
    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return cx + r2 * np.cos(phi), cy + r1 * np.sin(phi)


def _inside(x, y, r1, r2, cx, cy):
    return ((x - cx) / r2) ** 2 + ((y - cy) / r1) ** 2 < 1.0


def ellipses_approach(rA1, rA2, rB1, rB2, d, b, n=1500):
    """Return dict: intersect (bool), s_min (float), phi_A, phi_B (rad)."""
    cxB = rA2 + rB2 + d
    xa, ya = _pts(rA1, rA2, 0.0, 0.0, n)
    xb, yb = _pts(rB1, rB2, cxB, b, n)
    dist = np.hypot(xa[:, None] - xb[None, :], ya[:, None] - yb[None, :])
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    a_in_b = _inside(xa, ya, rB1, rB2, cxB, b)
    b_in_a = _inside(xb, yb, rA1, rA2, 0.0, 0.0)
    # crossing: some A points inside B, others outside (or vice versa); or enclosure
    intersect = bool(a_in_b.any() or b_in_a.any())
    phi = 2.0 * np.pi / n
    return {"intersect": intersect, "s_min": float(dist[i, j]),
            "phi_A": float(i * phi), "phi_B": float(j * phi)}


def signed_gap(rA1, rA2, rB1, rB2, d, b, n=1500):
    r = ellipses_approach(rA1, rA2, rB1, rB2, d, b, n)
    return -r["s_min"] if r["intersect"] else r["s_min"]


def d_from_s_over_b(aA, cA, aB, cB, b, s_over_b, tol=1e-4, n=1200):
    """Offset d that gives closest approach s = s_over_b * b. NaN if impossible."""
    s = s_over_b * b
    lo = -(cA + cB)                 # cracks directly opposite each other
    if signed_gap(aA, cA, aB, cB, lo, b, n) > s:
        return float("nan")
    hi = max(s, 1e-12)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if signed_gap(aA, cA, aB, cB, mid, b, n) < s:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * max(s, 1e-12):
            break
    return 0.5 * (lo + hi)
