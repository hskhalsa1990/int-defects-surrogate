"""idpy_cli - command line for the int_defects Python tools (no MATLAB/Abaqus needed).

  python idpy_cli.py approach --aA 2 --cA 5 --aB 2 --cB 5 --d 1 --b 10
  python idpy_cli.py dfroms   --aA 2 --cA 5 --aB 2 --cB 5 --b 10 --sb 0.3
  python idpy_cli.py sweep    --aA 2 3 --cA 5 --aB 2 --cB 5 --b 10 --sb 0.2 0.4 --out sweep.csv
  python idpy_cli.py factor   --csv k_data.csv --plot if.png
  python idpy_cli.py draw     --aA 2 --cA 5 --aB 2 --cB 5 --d 1 --b 10 --out pair.png
  python idpy_cli.py draw3d   --aA 2 --cA 5 --aB 2 --cB 5 --d 1 --b 10 --out pair3d.png
  python idpy_cli.py factor3d --csv k_data.csv --a 2 --c 5 --out if3d.png
  python idpy_cli.py params   --b 10 --aA1b 0.2 --ar 0.5 --sb 0.7 0.8 0.9 --out params.csv   (opposite cracks)
"""
import argparse
import json
import sys
import numpy as np
import idpy_geometry as G
import idpy_rules as R
import idpy_factor as F
import idpy_plot as P
import idpy_sweep as S
import idpy_3d as P3
import idpy_params as PR


def _geo(p, many=False):
    p.add_argument("--aA", type=float, nargs="+" if many else 1, required=True)
    p.add_argument("--cA", type=float, nargs="+" if many else 1, required=True)
    p.add_argument("--aB", type=float, nargs="+" if many else 1, required=True)
    p.add_argument("--cB", type=float, nargs="+" if many else 1, required=True)
    p.add_argument("--b", type=float, nargs="+" if many else 1, required=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("approach"); _geo(p); p.add_argument("--d", type=float, required=True)
    p.add_argument("--k", type=float, default=0.5); p.add_argument("--ref", default="min_a", choices=list(R.REFS))
    p = sub.add_parser("dfroms"); _geo(p); p.add_argument("--sb", type=float, required=True)
    p = sub.add_parser("sweep"); _geo(p, True)
    p.add_argument("--d", type=float, nargs="*"); p.add_argument("--sb", type=float, nargs="*")
    p.add_argument("--k", type=float, default=0.5); p.add_argument("--ref", default="min_a", choices=list(R.REFS))
    p.add_argument("--out", default="sweep.csv")
    p = sub.add_parser("factor"); p.add_argument("--csv", required=True); p.add_argument("--plot")
    p = sub.add_parser("draw"); _geo(p); p.add_argument("--d", type=float, required=True)
    p.add_argument("--out", default="pair.png")
    p = sub.add_parser("draw3d"); _geo(p); p.add_argument("--d", type=float, required=True)
    p.add_argument("--out", default="pair3d.png")
    p = sub.add_parser("factor3d"); p.add_argument("--csv", required=True)
    p.add_argument("--a", type=float, required=True); p.add_argument("--c", type=float, required=True)
    p.add_argument("--out", default="if3d.png")
    p = sub.add_parser("params")
    p.add_argument("--b", type=float, default=10.0); p.add_argument("--aA1b", type=float, default=0.2)
    p.add_argument("--ar", type=float, default=0.5, help="aA1/aA2"); p.add_argument("--sb", type=float, nargs="+", required=True)
    p.add_argument("--same-side", action="store_true"); p.add_argument("--out", default="params.csv")
    a = ap.parse_args(argv)

    if a.cmd == "approach":
        r = G.ellipses_approach(a.aA[0], a.cA[0], a.aB[0], a.cB[0], a.d, a.b[0])
        rule = R.CombinationRule(a.k, a.ref)
        s = 0.0 if r["intersect"] else r["s_min"]
        r.update(s_over_b=s / a.b[0], combine=r["intersect"] or bool(rule.combine(s, a.aA[0], a.cA[0], a.aB[0], a.cB[0])))
        print(json.dumps(r, indent=2))
    elif a.cmd == "dfroms":
        d = G.d_from_s_over_b(a.aA[0], a.cA[0], a.aB[0], a.cB[0], a.b[0], a.sb)
        print(json.dumps({"d": d}))
    elif a.cmd == "sweep":
        rows = S.sweep(a.aA, a.cA, a.aB, a.cB, a.b, a.d, a.sb, R.CombinationRule(a.k, a.ref))
        S.write_csv(rows, a.out); print(f"{len(rows)} rows -> {a.out}")
    elif a.cmd == "factor":
        pos, ks, kp = F.read_csv(a.csv); iff = F.interaction_factor(ks, kp)
        print(json.dumps(F.summary(pos, iff), indent=2))
        if a.plot:
            P.plot_factor(pos, ks, kp, iff, a.plot); print("plot ->", a.plot)
    elif a.cmd == "draw":
        P.plot_pair(a.aA[0], a.cA[0], a.aB[0], a.cB[0], a.d, a.b[0], a.out); print("plot ->", a.out)
    elif a.cmd == "draw3d":
        P3.plot_pair_3d(a.aA[0], a.cA[0], a.aB[0], a.cB[0], a.d, a.b[0], a.out); print("plot ->", a.out)
    elif a.cmd == "factor3d":
        pos, ks, kp = F.read_csv(a.csv)
        P3.plot_factor_3d(a.a, a.c, pos, F.interaction_factor(ks, kp), a.out); print("plot ->", a.out)
    elif a.cmd == "params":
        base = PR.Natural(b=a.b, aA1_over_b=a.aA1b, aA1_over_aA2=a.ar, opposite=not a.same_side)
        if a.same_side:   # for same-side cracks the values are read as d/b
            rows = [dict(d_over_b=x, **PR.derive(PR.Natural(**{**base.__dict__, "d_over_b": x}))) for x in a.sb]
        else:
            rows = PR.batch(base, a.sb)
        (PR.write_json if a.out.endswith(".json") else PR.write_csv)(rows, a.out)
        print(f"{len(rows)} parameter sets -> {a.out}; valid: {sum(r['valid'] for r in rows)}")


if __name__ == "__main__":
    sys.exit(main())
