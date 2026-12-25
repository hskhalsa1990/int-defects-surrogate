import csv
import numpy as np
import pytest
import idpy_surrogate as S
import idpy_params as PR


def test_plan_and_load(tmp_path):
    cases = S.plan(20)
    assert len(cases) == 20 and all(c["valid"] for c in cases)
    PR.write_csv(cases, tmp_path / "c.csv")
    with open(tmp_path / "r.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "position", "K_single", "K_pair"])
        for c in cases:
            w.writerows([[c["case_id"], p, 10, 12] for p in (0, 0.5, 1)])
    X, y, ids = S.load_dataset(tmp_path / "c.csv", tmp_path / "r.csv")
    assert X.shape == (60, 6) and np.allclose(y, 1.2)
    tr, va, te = S.split_by_case(ids)
    assert not set(ids[tr]) & set(ids[te]) and not set(ids[va]) & set(ids[te])


def test_no_extrapolation():
    meta = {"features": ["a"], "min": [0.0], "max": [1.0]}
    with pytest.raises(ValueError):
        S.check_range([2.0], meta)


def test_same_side_and_check(tmp_path):
    cases = S.plan(5, same_side=True)
    assert all(c["d"] > 0 and c["yB"] == 0 for c in cases)
    PR.write_csv(cases, tmp_path / "c.csv")
    (tmp_path / "r.csv").write_text("case_id,position,K_single,K_pair\n1,0,10,12\n")
    rep = S.check(tmp_path / "c.csv", tmp_path / "r.csv")
    assert rep["cases_missing"] == [2, 3, 4, 5] and rep["cases_under_5_positions"] == [1]


def test_plan_is_prefix_stable():
    assert S.plan(3) == S.plan(8)[:3]


def test_demo_data(tmp_path):
    S.demo(20, tmp_path / "c.csv", tmp_path / "r.csv")
    X, y, ids = S.load_dataset(tmp_path / "c.csv", tmp_path / "r.csv")
    assert len(np.unique(ids)) == 20 and (y >= 1).all()
    assert "synthetic" in (tmp_path / "r.csv").read_text().splitlines()[0]


def test_crack_b(tmp_path):
    S.demo(20, tmp_path / "c.csv", tmp_path / "r.csv")
    ya = S.load_dataset(tmp_path / "c.csv", tmp_path / "r.csv")[1]
    yb = S.load_dataset(tmp_path / "c.csv", tmp_path / "r.csv", "B")[1]
    assert len(ya) == len(yb) == 220 and not np.allclose(ya, yb)


def test_rule_comparison(tmp_path):
    import idpy_rules as R
    import idpy_surrogate_compare as C
    S.demo(20, tmp_path / "c.csv", tmp_path / "r.csv")
    never = C.compare(tmp_path / "c.csv", tmp_path / "r.csv", R.CombinationRule(0.0), 0.99)
    assert len(never) == 20 and all(r["verdict"] == "missed" for r in never)
    always = C.compare(tmp_path / "c.csv", tmp_path / "r.csv", R.CombinationRule(1e6), 9)
    assert all(r["verdict"] == "combined_low" and r["cracks"] == "AB" for r in always)


def test_buried_b(tmp_path):
    import idpy_geometry as G
    cases = S.plan(5, buried=True)
    assert len(cases) == 5
    for c in cases:
        assert c["yB"] + c["aB1"] <= 9.5 and c["yB"] - c["aB1"] >= 1.5 - 1e-9
        s = G.ellipses_approach(c["aA1"], c["aA2"], c["aB1"], c["aB2"], c["d"], c["yB"])["s_min"]
        assert abs(s - c["s_over_b"] * 10) < 0.02 * s
    PR.write_csv(cases, tmp_path / "c.csv")
    assert S.features_in(tmp_path / "c.csv")[-1] == "d2_over_b"


def test_numpy_train_predict(tmp_path):
    S.demo(30, tmp_path / "c.csv", tmp_path / "r.csv")
    rep = S.train(tmp_path / "c.csv", tmp_path / "r.csv", tmp_path / "m",
                  epochs=300, members=2, backend="numpy")
    assert rep["mean_abs_error"] < 0.03 and "WARNING" in rep
    X = S.load_dataset(tmp_path / "c.csv", tmp_path / "r.csv")[0]
    pos, mean, spread, _ = S.predict(tmp_path / "m", [float(v) for v in np.median(X[:, :-1], 0)])
    assert len(pos) == len(mean) == len(spread) == 21 and np.isfinite(mean).all()


def test_suggest(tmp_path):
    S.demo(30, tmp_path / "c.csv", tmp_path / "r.csv")
    S.train(tmp_path / "c.csv", tmp_path / "r.csv", tmp_path / "m",
            epochs=100, members=2, backend="numpy")
    before = (tmp_path / "c.csv").read_text().splitlines()
    new = S.suggest(tmp_path / "m", tmp_path / "c.csv", n=5, pool=300)
    after = (tmp_path / "c.csv").read_text().splitlines()
    assert [c["case_id"] for c in new] == [31, 32, 33, 34, 35]
    assert after[:31] == before and len(after) == 36
    assert S.check(tmp_path / "c.csv", tmp_path / "r.csv")["cases_missing"] == [31, 32, 33, 34, 35]


def test_plan_will_not_overwrite(tmp_path):
    path = tmp_path / "c.csv"
    S.main(["plan", "--n", "5", "--out", str(path)])
    S.main(["plan", "--n", "8", "--out", str(path)])  # extending is fine
    before = path.read_text()
    with pytest.raises(SystemExit):
        S.main(["plan", "--n", "4", "--out", str(path)])
    with pytest.raises(SystemExit):
        S.main(["plan", "--n", "8", "--same-side", "--out", str(path)])
    assert path.read_text() == before
    S.main(["plan", "--n", "4", "--out", str(path), "--force"])
    assert len(path.read_text().splitlines()) == 5
