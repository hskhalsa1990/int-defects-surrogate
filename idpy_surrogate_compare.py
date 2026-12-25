"""Compare a combination rule with interaction factors (FE results.csv). No TensorFlow needed.

  python idpy_surrogate_compare.py --k 0.5 --ref min_a --limit 1.1

A case is "missed" if the rule treats the cracks as separate although the peak IF is
above --limit, and "combined_low" if the rule combines them although it is not.
--limit is YOUR acceptance level; 1.1 is only a placeholder. This checks the decision
whether to combine, not the K of the combined flaw a code would then assess.
"""
import argparse
import csv

import idpy_rules as R
import idpy_surrogate as S


def judge(features, x, peak_if, rule, limit, b=10.0):
    """Rule decision for one geometry (x in feature order) against its peak IF."""
    g = S.geometry(features, x, b)
    s = x[features.index("s_over_b")] * b if "s_over_b" in features else g["d"]
    combine = bool(rule.combine(s, g["aA1"], g["aA2"], g["aB1"], g["aB2"]))
    if combine:
        verdict = "combined_low" if peak_if <= limit else "agrees"
    else:
        verdict = "missed" if peak_if > limit else "agrees"
    return {"s": s, "rule_combines": combine, "peak_IF": float(peak_if), "verdict": verdict}


def compare(cases_path, results_path, rule, limit):
    """One row per case. Peak IF is over every position and every crack with results."""
    features = S.features_in(cases_path)
    peak, cracks = {}, {}
    for crack in "AB":
        try:
            _, y, ids = S.load_dataset(cases_path, results_path, crack)
        except ValueError as e:
            if str(e).startswith("no results for crack"):
                continue
            raise
        for cid, v in zip(ids.tolist(), y.tolist()):
            peak[cid] = max(v, peak.get(cid, v))
            cracks.setdefault(cid, set()).add(crack)
    rows = []
    with open(cases_path, newline="") as f:
        for r in csv.DictReader(f):
            cid = int(r["case_id"])
            if cid in peak:
                out = judge(features, [float(r[k]) for k in features], peak[cid], rule,
                            limit, float(r["b"]))
                rows.append(dict(case_id=cid, cracks="".join(sorted(cracks[cid])), **out))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cases", default="cases.csv")
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--k", type=float, default=0.5)
    ap.add_argument("--ref", choices=list(R.REFS), default="min_a")
    ap.add_argument("--limit", type=float, default=1.1)
    ap.add_argument("--out", default="rule_comparison.csv")
    a = ap.parse_args(argv)
    rows = compare(a.cases, a.results, R.CombinationRule(a.k, a.ref), a.limit)
    with open(a.results, newline="") as f:
        if "synthetic" in csv.DictReader(f).fieldnames:
            print(S.SYNTHETIC_WARNING)
    S.PR.write_csv(rows, a.out)
    for v in ("agrees", "missed", "combined_low"):
        print(f"{v}: {sum(r['verdict'] == v for r in rows)}")
    print(f"{sum(r['cracks'] != 'AB' for r in rows)} cases have only one crack's results")
    print(f"{len(rows)} cases -> {a.out}")


if __name__ == "__main__":
    main()
