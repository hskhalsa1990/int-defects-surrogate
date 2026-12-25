"""Streamlit dashboard:  streamlit run app_streamlit.py"""
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import idpy_geometry as G
import idpy_rules as R
import idpy_factor as F
import idpy_plot as P
import idpy_3d as P3
import idpy_sweep as S
import idpy_params as PR
import idpy_surrogate_tab as ST

st.set_page_config(page_title="int_defects tools", layout="wide")
st.title("int_defects - flaw interaction tools")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Geometry", "Sweep", "Interaction factor", "Abaqus parameters", "Surrogate"])


def _fig_bytes(fn, *a, **k):
    buf = io.BytesIO(); import tempfile, os
    p = tempfile.mktemp(suffix=".png"); fn(*a, p, **k)
    with open(p, "rb") as f: data = f.read()
    os.remove(p); return data


with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        b = st.number_input("Thickness b", 1.0, 1000.0, 10.0)
        aA = st.number_input("aA (depth A)", 0.1, 500.0, 2.0); cA = st.number_input("cA (half-length A)", 0.1, 500.0, 5.0)
        aB = st.number_input("aB (depth B)", 0.1, 500.0, 2.0); cB = st.number_input("cB (half-length B)", 0.1, 500.0, 5.0)
        opp = st.checkbox("Cracks on opposite surfaces", True)
        d = st.slider("d (gap in x, negative = overhang)", float(-(cA + cB)), float(3 * b), 1.0)
        k = st.slider("combine if s <= k x ref", 0.0, 3.0, 0.5, 0.05)
        ref = st.selectbox("ref", list(R.REFS))
    with c2:
        r = G.ellipses_approach(aA, cA, aB, cB, d, b) if opp else None
        if r:
            s = 0.0 if r["intersect"] else r["s_min"]
            comb = r["intersect"] or R.CombinationRule(k, ref).combine(s, aA, cA, aB, cB)
            m1, m2, m3 = st.columns(3)
            m1.metric("s (closest approach)", f"{s:.3f}"); m2.metric("s / b", f"{s / b:.3f}"); m3.metric("combine?", "YES" if comb else "no")
        else:
            st.info("Same-side cracks: closest approach is simply d for separated cracks.")
        st.image(_fig_bytes(P.plot_pair, aA, cA, aB, cB, d, b, opposite=opp))
        st.image(_fig_bytes(P3.plot_pair_3d, aA, cA, aB, cB, d, b, opposite=opp))

with tab2:
    st.write("Parametric sweep (opposite-side cracks, by s/b)")
    sb = st.text_input("s/b values", "0.7, 0.8, 0.9")
    depths = st.text_input("aA values", "2, 3")
    if st.button("Run sweep"):
        rows = S.sweep([float(x) for x in depths.split(",")], [5.0], [2.0], [5.0], [10.0],
                       s_over_b_values=[float(x) for x in sb.split(",")], rule=R.CombinationRule(0.5, "min_a"))
        df = pd.DataFrame(rows, columns=S.HEADER); st.dataframe(df)
        st.download_button("Download CSV", df.to_csv(index=False), "sweep.csv")

with tab3:
    st.write("Upload CSV with columns: position, K_single, K_pair")
    up = st.file_uploader("CSV", type="csv")
    if up:
        df = pd.read_csv(up, header=None, comment="#")
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        pos, ks, kp = df[0].values, df[1].values, df[2].values
        iff = F.interaction_factor(ks, kp)
        st.json(F.summary(pos, iff))
        st.image(_fig_bytes(P.plot_factor, pos, ks, kp, iff))
        a_ = st.number_input("crack depth a (for 3D)", 0.1, 500.0, 2.0); c_ = st.number_input("half-length c", 0.1, 500.0, 5.0)
        st.image(_fig_bytes(P3.plot_factor_3d, a_, c_, pos, iff))

with tab4:
    st.write("Derived model parameters for the Abaqus templates (surface cracks).")
    n = PR.Natural(
        b=st.number_input("b", 1.0, 1000.0, 10.0, key="pb"),
        aA1_over_b=st.number_input("aA1/b", 0.01, 0.9, 0.2), aA1_over_aA2=st.number_input("aA1/aA2", 0.05, 5.0, 0.5),
        aB1_over_aA1=st.number_input("aB1/aA1", 0.1, 3.0, 1.0),
        opposite=st.checkbox("opposite", True, key="po"), single=st.checkbox("single crack", False))
    if not n.single:
        n.s_over_b = st.number_input("s/b", 0.0, 5.0, 0.8) if n.opposite else None
        if not n.opposite:
            n.d_over_b = st.number_input("d/b", 0.0, 10.0, 1.0)
    try:
        res = PR.derive(n); st.json(res)
        st.download_button("Download JSON", __import__("json").dumps(res, indent=2), "model_params.json")
    except Exception as e:
        st.error(str(e))

with tab5:
    ST.render(st)
