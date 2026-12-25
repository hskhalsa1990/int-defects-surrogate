# int_defects (+ Python companion tools)

Original: MATLAB toolbox **int_defects v1.2.0** by Harry Coules (MIT licence) - interaction of
co-planar crack-like flaws using Abaqus. See `README_original_matlab.txt` and
`int_defects_User_Guide.pdf`. MATLAB `.m` files are unchanged.

![int_defects logo](int_defects_logo_2.jpg)

## Diagrams

### 360° view of a flaw pair
![360 degree view of two cracks in a plate](fig_pair_360.gif)

| 2D geometry | 3D geometry |
|:---:|:---:|
| ![2D flaw pair](fig_pair_2d.png) | ![3D flaw pair](fig_pair_3d.png) |

### Interaction factor (illustrative)
These two plots use **made-up K values** to show the output format. They are not FE results.

| 2D | 3D |
|:---:|:---:|
| ![Interaction factor 2D](fig_factor_2d.png) | ![Interaction factor 3D](fig_factor_3d.png) |

### Surrogate workflow
```mermaid
flowchart LR
    A[Plan cases] --> B[Run in Abaqus]
    B --> C[Extract K values]
    C --> D[Check and train]
    D --> E[Predict interaction factor]
    D --> F[Suggest new cases]
    F --> B
```

## New: Python tools (work without MATLAB or Abaqus)
Install: `pip install -r requirements.txt` (core tools need only numpy + matplotlib; pandas/streamlit only for the dashboard)

| Command | What it does |
|---|---|
| `python idpy_cli.py approach --aA 2 --cA 5 --aB 2 --cB 5 --d 1 --b 10` | closest approach s, s/b, intersect flag, combine check |
| `python idpy_cli.py dfroms --aA 2 --cA 5 --aB 2 --cB 5 --b 10 --sb 0.7` | offset d for a target s/b (NaN if impossible) |
| `python idpy_cli.py sweep --aA 2 3 --cA 5 --aB 2 --cB 5 --b 10 --sb 0.7 0.9 --out sweep.csv` | parametric geometry sweep to CSV |
| `python idpy_cli.py factor --csv k.csv --plot if.png` | interaction factor K_pair/K_single (CSV: position,K_single,K_pair) |
| `python idpy_cli.py draw ... --out pair.png` | 2D picture of the flaw pair |

Geometry: crack A centred at (0,0), crack B at (cA+cB+d, b); a = depth, c = half-length,
b = plate thickness, d = gap between crack ends in x (negative = overhang).
Note: for two opposite-surface cracks the smallest possible s is b - aA - aB.

Combination rules (`idpy_rules.py`) are configurable (`--k`, `--ref`). The default is only an
example - set it from the current edition of your code (ASME XI / BS 7910 / API 579).

Tests: `python -c "import test_idpy as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]"`
(or `pytest`).

## Round 2 additions
- **3D plots** (`idpy_3d.py`): `draw3d` shows the plate and both crack faces; `factor3d` shows the interaction factor as height/colour along the crack front.
- **Streamlit dashboard**: `streamlit run app_streamlit.py` - tabs: Geometry (2D+3D, combine check), Sweep (CSV download), Interaction factor (CSV upload), Abaqus parameters (JSON download). The dashboard was syntax-checked but not launched here.
- **Abaqus parameter generator** (`idpy_params.py`, CLI `params`): Python port of the core of `int_defects_calc_model_params.m` for surface cracks - computes aA1/aA2/aB1/aB2, d, crack positions, crack-tip zone radii, plate sizes, element sizes and validity checks (tip zones clashing, zones past plate faces) and writes CSV/JSON. It does NOT yet write the final Abaqus `.py`/`.inp`; use `int_defects_write_py.m` for that. Not run against Abaqus. Subsurface cracks and pipes are not covered.

## Neural-network surrogate (`idpy_surrogate.py`)
Predicts the interaction factor on crack A for two surface cracks (opposite-side, or same-side with `plan --same-side`).
Trains 5 networks; `predict` reports their mean and spread. Run `check` before `train`.
Install: `pip install -r requirements-ml.txt`

1. `python idpy_surrogate.py plan --n 200` writes `cases.csv` (edit `RANGES` first).
2. Run the cases in Abaqus. Fill `results.csv`: `case_id,position,K_single,K_pair`
   (`position` 0..1 along the crack A front, same direction in every case).
3. `python idpy_surrogate.py train`
4. `python idpy_surrogate.py predict --aAb 0.3 --arA 0.5 --aBaA 1 --arB 0.5 --spacing 0.5`

TensorFlow is optional. Without it, `train` uses the NumPy network in `idpy_numpy_nn.py`
(force it with `--backend numpy`). The NumPy path has been run on made-up demo data only;
the TensorFlow path has not been run. Check predictions against FE before relying on them.

### Running the cases in Abaqus (needs MATLAB and Abaqus)
From the toolbox folder:

    int_defects_write_inp_cases('cases.csv','example_A2_paramRangeStruct_elastic_twin.mat','abaqus',600)
    int_defects_run_cases('abaqus',44000,4)

Models go to `abaqus_runs/case_NNNN/pair` and `single`, so `case_NNNN` matches `case_id`.
Check the base file's material, load and output settings first. These two scripts
have not been run. Then:

    int_defects_extract_K_cases('results.csv')

This writes K_I for crack A (also not run yet), ready for `idpy_surrogate.py check`.

### Choosing the next cases
After a first `train`, `python idpy_surrogate.py suggest --n 20` appends 20 cases to `cases.csv`
where the networks disagree most. Run the Abaqus write, run and extract steps again, then retrain.
`plan` now refuses to change or drop existing cases unless you pass `--force`.
Disagreement is only a guide to where error may be large.

### Demo with made-up data (no Abaqus needed)
    python idpy_surrogate.py demo
    python idpy_surrogate.py train --cases demo_cases.csv --results demo_results.csv --model demo_model
    python idpy_surrogate.py predict --model demo_model --aAb 0.3 --arA 0.5 --aBaA 1 --arB 0.5 --spacing 0.5

This only tests that the code runs. The numbers have no physical meaning.

The dashboard has a "Surrogate" tab: `streamlit run app_streamlit.py`.

### Crack B
Each case now has a third model, `single_b`. Rerunning the write and run scripts adds only
what is missing. Train a second model:

    python idpy_surrogate.py train --crack B --model surrogate_model_B

Crack B alone is modelled as a front-surface crack: use only loading that is the same from
both surfaces. Check once that the second K table in a pair `.dat` really is crack B.

### Compare with a combination rule
    python idpy_surrogate_compare.py --k 0.5 --ref min_a --limit 1.1

Works from FE `results.csv` alone and writes `rule_comparison.csv`. `k`, `ref` and `limit`
are placeholders: use your code's values. The dashboard tab shows the same check.

### Surface crack A with buried crack B
    python idpy_surrogate.py plan --n 200 --buried-b
    python idpy_surrogate.py predict --aAb 0.3 --arA 0.5 --aBaA 0.8 --arB 0.5 --spacing 0.3 --d2 0.4

`aB1` is half the height of crack B. `d2_over_b` is the gap, in depth, from A's surface to the
top of B. Use separate folders and model names from the surface-crack work. Not yet verified:
that positions around the closed front of crack B start at the same point in the pair and
single models. Test one widely spaced case first: its factor should be close to 1 everywhere.

### J-integral with plasticity (two cracks)
Use a plasticity base file whose output requests include J (start from
`example_A3_paramRangeStruct_NASA_P1_3.mat`, then set its load and plate size for your `b`),
in a fresh folder. After running:

    int_defects_extract_K_cases('results_J.csv','j')
    python idpy_surrogate.py train --results results_J.csv --model surrogate_model_J

The factor is sqrt(J_pair/J_single) for ONE material and ONE load level. Not yet run.

### More training cases
`plan --n 400` keeps the first 200 cases and adds 200; only the new ones are written and run.
