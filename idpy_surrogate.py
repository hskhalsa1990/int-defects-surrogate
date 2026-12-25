"""idpy_surrogate - neural-network surrogate for the interaction factor IF = K_pair / K_single.

Covers two SURFACE cracks in a plate, opposite-side (spacing = s/b) or, with
--same-side on "plan", same-side (spacing = d/b); IF is for crack A, or crack B
with --crack B on "check" and "train" (use a separate --model folder for each).

  1. python idpy_surrogate.py plan --n 200            -> cases.csv (run these in Abaqus)
  2. put the results in results.csv with columns: case_id,position,K_single,K_pair
     position = 0..1 arc length along the crack A front (int_defects_extract_K_cases does this)
     python idpy_surrogate.py check       -> validates it, lists missing cases
  3. python idpy_surrogate.py train                   -> model folder + test-set errors
  4. python idpy_surrogate.py predict --aAb 0.3 --arA 0.5 --aBaA 1 --arB 0.5 --spacing 0.5

TensorFlow is optional: without it, train and predict use a NumPy network.
"""
import argparse
import csv
import importlib.util
import json
import os

import numpy as np

import idpy_geometry as G
import idpy_numpy_nn as N
import idpy_params as PR

# Sampling ranges. Edit to match the geometries you care about, BEFORE running "plan".
RANGES = {
    "aA1_over_b": (0.1, 0.6),
    "aA1_over_aA2": (0.2, 1.0),
    "aB1_over_aA1": (0.5, 1.5),
    "aB1_over_aB2": (0.2, 1.0),
    "s_over_b": (0.05, 1.0),
}
FEATURES = list(RANGES)
SAME_SIDE_D_OVER_B = (0.05, 1.0)


# Buried crack B: gap between crack A's surface and the top of crack B, over b
BURIED_D2_OVER_B = (0.15, 0.7)


def ranges_for(same_side, buried=False):
    if buried:
        return dict(RANGES, d2_over_b=BURIED_D2_OVER_B)
    if not same_side:
        return RANGES
    r = {k: v for k, v in RANGES.items() if k != "s_over_b"}
    r["d_over_b"] = SAME_SIDE_D_OVER_B
    return r


def features_in(path):
    """Feature names, taken from the columns of a cases file."""
    with open(path, newline="") as f:
        cols = csv.DictReader(f).fieldnames
    return list(ranges_for("d_over_b" in cols, "d2_over_b" in cols))


def natural(features, x):
    return PR.Natural(opposite="s_over_b" in features, **dict(zip(features, x)))


def geometry(features, x, b=10.0):
    """Derived sizes and validity for one geometry (x in feature order)."""
    q = dict(zip(features, x))
    if "d2_over_b" not in q:
        n = natural(features, x)
        n.b = b
        return PR.derive(n)
    # Crack A on the surface, crack B buried. aB1 is HALF the height of B.
    aA1 = q["aA1_over_b"] * b
    aA2 = aA1 / q["aA1_over_aA2"]
    aB1 = q["aB1_over_aA1"] * aA1
    aB2 = aB1 / q["aB1_over_aB2"]
    yB = q["d2_over_b"] * b + aB1
    s = q["s_over_b"] * b
    rpA, rpB = aA1 / 11, aB1 / 11
    d = float("nan")
    valid = yB + aB1 <= 0.95 * b and s > rpA + rpB  # far ligament and crack-tip zones
    if valid:
        d = G.d_from_s_over_b(aA1, aA2, aB1, aB2, yB, s / yB)
        valid = d == d
    return dict(aA1=aA1, aA2=aA2, aB1=aB1, aB2=aB2, d=d, yB=yB, b=b, valid=bool(valid))


def halton(i, base):
    """i-th term (from 1) of the Halton low-discrepancy sequence, in [0, 1)."""
    f, r = 1.0, 0.0
    while i:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def plan(n, seed=0, max_tries=None, same_side=False, buried=False):
    """Evenly spread valid geometries (shifted Halton sequence). Invalid ones are
    rejected. A smaller n gives the first cases of a larger one."""
    rng = np.random.default_rng(seed)
    ranges = ranges_for(same_side, buried)
    lo, hi = np.array(list(ranges.values())).T
    cases = []
    shift = rng.random(len(ranges))
    for i in range(1, (max_tries or 20 * n) + 1):
        if len(cases) == n:
            break
        u = (np.array([halton(i, q) for q in (2, 3, 5, 7, 11, 13)[:len(ranges)]]) + shift) % 1
        x = dict(zip(ranges, (float(v) for v in lo + (hi - lo) * u)))
        out = geometry(list(x), list(x.values()))
        if out["valid"]:
            cases.append(dict(case_id=len(cases) + 1, **x, **out))
    return cases


def check_overwrite(cases, path):
    """Refuse to replace a cases file unless the new plan keeps every existing case.
    Results and Abaqus folders are matched by case_id, so changing one mixes up data."""
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        old = list(csv.DictReader(f))
    features = list(ranges_for(bool(cases) and "d_over_b" in cases[0],
                               bool(cases) and "d2_over_b" in cases[0]))
    same = len(old) <= len(cases) and all(
        k in r and np.isclose(float(r[k]), c[k], rtol=1e-6, atol=0)
        for r, c in zip(old, cases) for k in features + ["case_id", "b"])
    if not same:
        raise ValueError(f"{path} has cases this plan would change or drop "
                         "(e.g. from suggest). Use another --out, or --force.")


def load_dataset(cases_path, results_path, crack="A"):
    """Join cases and FE results. Returns X (features + position), y (IF), case ids."""
    features = features_in(cases_path)
    with open(cases_path, newline="") as f:
        cases = {int(r["case_id"]): [float(r[k]) for k in features] for r in csv.DictReader(f)}
    X, y, ids = [], [], []
    with open(results_path, newline="") as f:
        for line, r in enumerate(csv.DictReader(f), start=2):
            if (r.get("crack") or "A") != crack:
                continue
            cid, pos = int(r["case_id"]), float(r["position"])
            ks, kp = float(r["K_single"]), float(r["K_pair"])
            if cid not in cases:
                raise ValueError(f"line {line}: case_id {cid} is not in {cases_path}")
            if not 0 <= pos <= 1 or not np.isfinite([ks, kp]).all() or ks <= 0:
                raise ValueError(f"line {line}: need 0<=position<=1, finite K, K_single>0")
            X.append(cases[cid] + [pos])
            y.append(kp / ks)
            ids.append(cid)
    if not ids:
        raise ValueError(f"no results for crack {crack} in {results_path}")
    return np.array(X, "float32"), np.array(y, "float32"), np.array(ids)


def check(cases_path, results_path, crack="A"):
    """Coverage and sanity of the FE results, without TensorFlow."""
    X, y, ids = load_dataset(cases_path, results_path, crack)
    with open(cases_path, newline="") as f:
        wanted = {int(r["case_id"]) for r in csv.DictReader(f)}
    points = {}
    for cid, row in zip(ids.tolist(), X):
        points.setdefault(cid, []).append(float(row[-1]))
    return {
        "cases_with_results": len(points),
        "cases_missing": sorted(wanted - set(points)),
        "cases_under_5_positions": sorted(c for c, p in points.items() if len(p) < 5),
        "cases_with_repeated_positions": sorted(c for c, p in points.items() if len(set(p)) < len(p)),
        "cases_with_IF_outside_0.9_to_3": sorted(set(ids[(y < 0.9) | (y > 3)].tolist())),
    }


SYNTHETIC_WARNING = "MADE-UP DATA: tests the code only. Do not use for engineering."


def demo(n=60, cases_path="demo_cases.csv", results_path="demo_results.csv", buried=False):
    """Write cases plus FAKE results from an invented formula with no FE basis."""
    cases = plan(n, buried=buried)
    PR.write_csv(cases, cases_path)
    with open(results_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "position", "K_single", "K_pair", "synthetic", "crack"])
        for c in cases:
            for pos in np.linspace(0, 1, 11):
                factor = 1 + 0.3 * c["aA1_over_b"] * c["aB1_over_aA1"] * (
                    1 - 0.6 * c["s_over_b"]) * (0.5 + 0.5 * np.sin(np.pi * pos))
                w.writerow([c["case_id"], round(float(pos), 3), 1.0, float(factor), 1, "A"])
                factor_b = 1 + (factor - 1) / c["aB1_over_aA1"]
                w.writerow([c["case_id"], round(float(pos), 3), 1.0, float(factor_b), 1, "B"])


def split_by_case(ids, seed=0):
    """70/15/15 split by CASE, so no geometry appears in two sets."""
    cases = np.random.default_rng(seed).permutation(np.unique(ids))
    if len(cases) < 20:
        raise ValueError("need results for at least 20 cases")
    k = max(1, int(round(0.15 * len(cases))))
    test = np.isin(ids, cases[:k])
    val = np.isin(ids, cases[k:2 * k])
    return ~(test | val), val, test


def pick_backend(backend="auto"):
    if backend != "auto":
        return backend
    return "tensorflow" if importlib.util.find_spec("tensorflow") else "numpy"


def train(cases_path, results_path, model_dir, epochs=2000, seed=0, members=5, crack="A",
          backend="auto"):
    backend = pick_backend(backend)
    if backend == "tensorflow":
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    X, y, ids = load_dataset(cases_path, results_path, crack)
    tr, va, te = split_by_case(ids, seed)
    if backend == "tensorflow":
        norm = tf.keras.layers.Normalization()
        norm.adapt(X[tr])
    with open(results_path, newline="") as f:
        synthetic = "synthetic" in csv.DictReader(f).fieldnames
    os.makedirs(model_dir, exist_ok=True)
    preds = []
    for i in range(members):
        if backend == "numpy":
            net = N.fit(X[tr], y[tr], X[va], y[va], epochs=epochs, seed=seed + i)
            N.save(net, os.path.join(model_dir, f"model_{i}.npz"))
            preds.append(N.predict(net, X[te]))
            continue
        tf.keras.utils.set_random_seed(seed + i)
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(X.shape[1],)),
            norm,
            tf.keras.layers.Dense(64, activation="swish"),
            tf.keras.layers.Dense(64, activation="swish"),
            tf.keras.layers.Dense(64, activation="swish"),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(3e-3), loss=tf.keras.losses.Huber(0.05))
        stop = tf.keras.callbacks.EarlyStopping(patience=150, restore_best_weights=True)
        model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=epochs,
                  batch_size=64, callbacks=[stop], verbose=0)
        model.save(os.path.join(model_dir, f"model_{i}.keras"))
        preds.append(model.predict(X[te], verbose=0).ravel())
    err = np.mean(preds, axis=0) - y[te]
    report = {
        "test_cases": int(len(np.unique(ids[te]))),
        "mean_abs_error": float(np.abs(err).mean()),
        "max_abs_error": float(np.abs(err).max()),
        "max_underprediction": float(max(0.0, -err.min())),  # unconservative side
    }
    if synthetic:
        report["WARNING"] = SYNTHETIC_WARNING
    used = X[tr | va, :-1]
    meta = {"features": features_in(cases_path), "members": members, "crack": crack, "backend": backend, "min": used.min(0).tolist(), "max": used.max(0).tolist(),
            "test_report": report}
    with open(os.path.join(model_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return report


def check_range(x, meta):
    """Refuse to extrapolate outside the trained range of any single feature."""
    if len(x) != len(meta["features"]):
        raise ValueError("this model needs: " + ", ".join(meta["features"]) + " (--d2 is for buried B only)")
    bad = [f"{k}={v:g} (trained {lo:.3g} to {hi:.3g})"
           for k, v, lo, hi in zip(meta["features"], x, meta["min"], meta["max"])
           if not lo <= v <= hi]
    if bad:
        raise ValueError("outside training range: " + "; ".join(bad))


def suggest(model_dir, cases_path, n=20, pool=2000, seed=1):
    """Append n new cases to the cases file, where the networks disagree most.
    Candidates stay inside the trained ranges and apart from existing cases."""
    with open(os.path.join(model_dir, "meta.json")) as f:
        meta = json.load(f)
    features = features_in(cases_path)
    if features != meta["features"]:
        raise ValueError(f"model and {cases_path} describe different kinds of geometry")
    with open(cases_path, newline="") as f:
        reader = csv.DictReader(f)
        columns, old = reader.fieldnames, list(reader)
    lo, hi = np.array(meta["min"]), np.array(meta["max"])
    width = np.where(hi > lo, hi - lo, 1)
    cands = plan(pool, seed=seed, same_side="d_over_b" in features, buried="d2_over_b" in features)
    X = np.array([[c[k] for k in features] for c in cands])
    inside = ((X >= lo) & (X <= hi)).all(1)
    cands, X = [c for c, ok in zip(cands, inside) if ok], X[inside]
    pos = np.linspace(0, 1, 11)
    rows = np.hstack([np.repeat(X, len(pos), 0), np.tile(pos, len(X))[:, None]]).astype("float32")
    spread = ensemble(model_dir, meta, rows).std(0).reshape(len(X), len(pos)).max(1)
    u = (X - lo) / width
    taken = (np.array([[float(r[k]) for k in features] for r in old]) - lo) / width
    dist = np.array([np.linalg.norm(taken - p, axis=1).min() for p in u])
    next_id = max(int(r["case_id"]) for r in old) + 1
    new = []
    while len(new) < n:
        # spread, discounted near cases already run or already chosen
        score = spread * np.minimum(dist / 0.3, 1)
        i = int(np.argmax(score))
        if score[i] <= 0:
            break
        new.append(dict(cands[i], case_id=next_id + len(new)))
        dist = np.minimum(dist, np.linalg.norm(u - u[i], axis=1))
    with open(cases_path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + new)
    return new


def ensemble(model_dir, meta, X):
    """Predictions of every member, shape (members, rows)."""
    path = os.path.join(model_dir, "model_{}.")
    if meta.get("backend", "tensorflow") == "numpy":
        return np.array([N.predict(N.load(path.format(i) + "npz"), X)
                         for i in range(meta["members"])])
    import tensorflow as tf

    return np.array([tf.keras.models.load_model(path.format(i) + "keras")
                     .predict(X, verbose=0).ravel() for i in range(meta["members"])])


def predict(model_dir, x, n_pos=21):
    with open(os.path.join(model_dir, "meta.json")) as f:
        meta = json.load(f)
    check_range(x, meta)
    if not geometry(meta["features"], x)["valid"]:
        raise ValueError("geometry fails the idpy_params validity checks")
    pos = np.linspace(0, 1, n_pos)
    X = np.array([list(x) + [p] for p in pos], "float32")
    preds = ensemble(model_dir, meta, X)
    return pos, preds.mean(0), preds.std(0), meta["test_report"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--out", default="cases.csv")
    p.add_argument("--force", action="store_true", help="overwrite existing cases")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--same-side", action="store_true")
    g.add_argument("--buried-b", action="store_true")
    sub.add_parser("demo").add_argument("--buried-b", action="store_true")
    p = sub.add_parser("check")
    p.add_argument("--crack", choices=["A", "B"], default="A")
    p.add_argument("--cases", default="cases.csv")
    p.add_argument("--results", default="results.csv")
    p = sub.add_parser("train")
    p.add_argument("--crack", choices=["A", "B"], default="A")
    p.add_argument("--cases", default="cases.csv")
    p.add_argument("--results", default="results.csv")
    p.add_argument("--model", default="surrogate_model")
    p.add_argument("--backend", choices=["auto", "tensorflow", "numpy"], default="auto")
    p = sub.add_parser("predict")
    p.add_argument("--model", default="surrogate_model")
    for flag in ("--aAb", "--arA", "--aBaA", "--arB", "--spacing"):
        p.add_argument(flag, type=float, required=True)
    p.add_argument("--d2", type=float, help="buried crack B models only")
    p = sub.add_parser("suggest")
    p.add_argument("--model", default="surrogate_model")
    p.add_argument("--cases", default="cases.csv")
    p.add_argument("--n", type=int, default=20)
    a = ap.parse_args(argv)

    if a.cmd == "plan":
        cases = plan(a.n, same_side=a.same_side, buried=a.buried_b)
        if not a.force:
            try:
                check_overwrite(cases, a.out)
            except ValueError as e:
                ap.error(str(e))
        PR.write_csv(cases, a.out)
        print(f"{len(cases)} of {a.n} requested cases -> {a.out}")
    elif a.cmd == "demo":
        demo(buried=a.buried_b)
        print(SYNTHETIC_WARNING)
        print("Next: python idpy_surrogate.py train --cases demo_cases.csv "
              "--results demo_results.csv --model demo_model")
    elif a.cmd == "check":
        print(json.dumps(check(a.cases, a.results, a.crack), indent=2))
    elif a.cmd == "suggest":
        new = suggest(a.model, a.cases, a.n)
        print(f"added {len(new)} cases to {a.cases}")
    elif a.cmd == "train":
        print(json.dumps(train(a.cases, a.results, a.model, crack=a.crack, backend=a.backend), indent=2))
    else:
        pos, vals, spread, report = predict(a.model, [a.aAb, a.arA, a.aBaA, a.arB, a.spacing]
                                            + ([] if a.d2 is None else [a.d2]))
        print("position  IF      spread")
        for q, v, e in zip(pos, vals, spread):
            print(f"{q:.2f}      {v:.4f}  {e:.4f}")
        print("test-set errors:", report)


if __name__ == "__main__":
    main()
