"""Streamlit tab for the idpy_surrogate model."""
import json
import os

import idpy_rules as R
import idpy_surrogate as S
import idpy_surrogate_compare as C

LABELS = {"aA1_over_b": "aA1/b", "aA1_over_aA2": "aA1/aA2", "aB1_over_aA1": "aB1/aA1",
          "aB1_over_aB2": "aB1/aB2", "s_over_b": "s/b (opposite side)",
          "d_over_b": "d/b (same side)", "d2_over_b": "ligament above buried B, /b"}


def render(st):
    import pandas as pd

    st.write("Neural-network estimate of the interaction factor.")
    folder = st.text_input("Model folder", "surrogate_model")
    meta_path = os.path.join(folder, "meta.json")
    if not os.path.exists(meta_path):
        st.info("No model in this folder. Train one first: python idpy_surrogate.py train")
        return
    with open(meta_path) as f:
        meta = json.load(f)
    st.write(f"This model predicts **crack {meta.get('crack', 'A')}**.")
    if "WARNING" in meta["test_report"]:
        st.error(meta["test_report"]["WARNING"])
    x = []
    for name, lo, hi in zip(meta["features"], meta["min"], meta["max"]):
        x.append(st.number_input(f"{LABELS[name]} (trained {lo:.3g} to {hi:.3g})",
                                 float(lo), float(hi), float((lo + hi) / 2),
                                 format="%.3f", key=f"sur_{folder}_{name}"))
    st.caption("Combination rule to compare with (set these to your code's values)")
    k = st.number_input("Rule: combine if s <= k x ref, k =", 0.0, 3.0, 0.5, key="sur_k")
    ref = st.selectbox("ref", list(R.REFS), key="sur_ref")
    limit = st.number_input("IF you accept without combining", 1.0, 3.0, 1.1, key="sur_limit")
    if not st.button("Predict", key="sur_predict"):
        return
    try:
        pos, mean, spread, report = S.predict(folder, x)
    except ImportError:
        st.error("This model needs TensorFlow: pip install -r requirements-ml.txt")
        return
    except Exception as e:
        st.error(str(e))
        return
    df = pd.DataFrame({"position": pos, "IF": mean, "spread": spread})
    m1, m2 = st.columns(2)
    m1.metric("Peak IF", f"{mean.max():.3f}")
    m2.metric("Largest spread", f"{spread.max():.3f}")
    out = C.judge(meta["features"], x, mean.max(), R.CombinationRule(k, ref), limit)
    decision = "combine" if out["rule_combines"] else "keep separate"
    text = f"Rule says {decision}; peak IF on this crack is {out['peak_IF']:.3f}."
    if out["verdict"] == "missed":
        st.warning(text + " The rule may be missing a significant interaction.")
    else:
        st.info(text)
    st.line_chart(df, x="position", y="IF")
    st.dataframe(df)
    st.download_button("Download CSV", df.to_csv(index=False), "surrogate_IF.csv")
    st.caption("Errors on the held-out test cases")
    st.json(report)
