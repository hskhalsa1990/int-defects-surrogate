import math
import numpy as np
import idpy_geometry as G
import idpy_factor as F
import idpy_rules as R


def test_far_apart_gap_equals_d():
    r = G.ellipses_approach(2, 5, 2, 5, 3.0, 0.0)
    assert not r["intersect"] and abs(r["s_min"] - 3.0) < 0.01


def test_overlap_intersects():
    assert G.ellipses_approach(2, 5, 2, 5, -4.0, 0.0)["intersect"]


def test_d_from_s_roundtrip():
    d = G.d_from_s_over_b(2, 5, 2, 5, 10, 0.7)
    s = G.ellipses_approach(2, 5, 2, 5, d, 10)["s_min"]
    assert abs(s / 10 - 0.7) < 0.01


def test_d_impossible_is_nan():
    assert math.isnan(G.d_from_s_over_b(4, 5, 4, 5, 10, 0.05))


def test_interaction_factor():
    f = F.interaction_factor([1, 2, 0], [1.5, 2, 1])
    assert f[0] == 1.5 and f[1] == 1.0 and np.isnan(f[2])


def test_rule():
    assert R.CombinationRule(0.5, "min_a").combine(0.9, 2, 5, 3, 5)
    assert not R.CombinationRule(0.5, "min_a").combine(1.1, 2, 5, 3, 5)


def test_params():
    import idpy_params as PR
    ok = PR.derive(PR.Natural(opposite=True, s_over_b=0.8))
    assert ok["valid"] and abs(ok["aA2"] - 4.0) < 1e-9
    bad = PR.derive(PR.Natural(opposite=True, s_over_b=0.5))
    assert not bad["valid"]
    assert PR.derive(PR.Natural(single=True))["valid"]


def test_3d_runs(tmp_path=None):
    import idpy_3d as P3, tempfile, os
    p = tempfile.mktemp(suffix=".png"); P3.plot_pair_3d(2, 5, 2, 5, 1, 10, p)
    assert os.path.getsize(p) > 1000
