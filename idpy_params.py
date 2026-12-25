"""idpy_params - Abaqus model-parameter generator (Python port of the core of
int_defects_calc_model_params.m for two SURFACE cracks / single surface crack).

It computes the derived geometry that the Abaqus template scripts need
(aA1, aA2, aB1, aB2, d, xA, xB, yA, yB, crack-tip zone radii rp, plate sizes, element
sizes) and checks validity (crack-tip zones intersecting, zones past plate faces).
Output: JSON / CSV parameter sets. NOT covered: subsurface cracks, pipes, mesh-edge
coordinates and material/step strings - those are still written by the MATLAB
int_defects_write_py.m. NOTE: this port has not been run against Abaqus.
"""
import csv
import json
from dataclasses import dataclass, asdict
from idpy_geometry import ellipses_approach, d_from_s_over_b


@dataclass
class Natural:
    b: float = 10.0
    aA1_over_b: float = 0.2
    aA1_over_aA2: float = 0.5
    aB1_over_aA1: float = 1.0
    aB1_over_aB2: float = None      # None -> same aspect ratio as A
    opposite: bool = False
    single: bool = False
    d_over_b: float = None
    s_over_b: float = None          # opposite-side cracks only
    overlap_ratio: float = None     # opposite-side cracks only
    j_integral: bool = False        # doubles outer zone radius like the MATLAB code
    n_rad2: int = 5
    pl_half_width: float = None     # default 50 b
    pl_depth: float = None          # default 100 b


def derive(n: Natural):
    b = n.b
    aA1 = n.aA1_over_b * b
    aA2 = aA1 / n.aA1_over_aA2
    aB1 = n.aB1_over_aA1 * aA1
    ratioB = n.aB1_over_aB2 or n.aA1_over_aA2
    aB2 = aB1 / ratioB
    note, valid = "Okay", True

    if n.single:
        d = float("nan")
    elif n.d_over_b is not None:
        d = n.d_over_b * b
    elif n.overlap_ratio is not None:
        if not n.opposite:
            raise ValueError("overlap_ratio only for opposite-side cracks")
        d = -n.overlap_ratio * (aA2 + aB2)
    elif n.s_over_b is not None:
        if not n.opposite:
            raise ValueError("s_over_b only for opposite-side cracks")
        d = d_from_s_over_b(aA1, aA2, aB1, aB2, b, n.s_over_b, 1e-4)
        if d != d:
            valid, note = False, "Required separation for opposite-side cracks is too small."
    else:
        raise ValueError("define spacing: d_over_b, s_over_b or overlap_ratio (or single=True)")
    if not n.single and not n.opposite and d is not None and d == d and d < 0:
        raise ValueError("same-side cracks cannot have negative d")

    xA = 0.0 if n.single else aA2 + d / 2
    xB = float("nan") if n.single else -(aB2 + d / 2)
    yA = 0.0
    yB = float("nan") if n.single else (b if n.opposite else 0.0)

    rpA2 = aA1 / 21 if n.aA1_over_aA2 > 2 else aA1 / 11
    rpB2 = aB1 / 21 if ratioB > 2 else aB1 / 11
    if n.j_integral:
        rpA2 *= 2; rpB2 *= 2
    rpA1, rpB1 = rpA2 / (n.n_rad2 + 1), rpB2 / (n.n_rad2 + 1)

    if not n.single and valid:
        halve = False
        def clash():
            if n.opposite:
                r = ellipses_approach(aA1 + rpA2, aA2 + rpA2, aB1 + rpB2, aB2 + rpB2, d - rpA2 - rpB2, b)
                return r["intersect"] or r["s_min"] < rpA1 or r["s_min"] < rpB1
            return d <= rpA2 + rpB2
        if clash():
            rpA1, rpB1, rpA2, rpB2 = rpA1 / 2, rpB1 / 2, rpA2 / 2, rpB2 / 2
            if clash():
                valid, note = False, "Cracks too close for crack-tip element zones."
            else:
                note = "Crack-tip zone sizes halved - treat results with caution."
    if aA1 <= rpA2 or b <= aA1 + rpA2:
        valid, note = False, "Crack A tip zone extends beyond a plate face."
    if not n.single and (aB1 <= rpB2 or b <= aB1 + rpB2):
        valid, note = False, "Crack B tip zone extends beyond a plate face."

    plHW = n.pl_half_width or 50 * b
    plD = n.pl_depth or 100 * b
    elSizeASide = min(rpA2 / 3, 0.19 * b)
    out = dict(b=b, aA1=aA1, aA2=aA2, aB1=aB1, aB2=aB2, d=d, xA=xA, xB=xB, yA=yA, yB=yB,
               rpA1=rpA1, rpA2=rpA2, rpB1=rpB1, rpB2=rpB2, plHalfWidth=plHW, plDepth=plD,
               boundBoxMag=2 * max(plD, plHW), elSizeASide=elSizeASide,
               elSize3=min(0.1 * b, (b - aA1 - rpA2) / 2), valid=valid, comment=note)
    return out


def write_json(sets, path):
    with open(path, "w") as f:
        json.dump(sets, f, indent=2)


def write_csv(sets, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sets[0].keys())); w.writeheader(); w.writerows(sets)


def batch(base: Natural, s_over_b_list):
    rows = []
    for s in s_over_b_list:
        d = asdict(base); d["s_over_b"] = s
        rows.append(dict(s_over_b=s, **derive(Natural(**d))))
    return rows
