# Changelog

## Unreleased
- FIX `plan` could silently overwrite existing cases and reuse their case_id; now needs `--force`
- NEW `suggest`: add FE cases where the ensemble disagrees most
- NEW NumPy training backend (idpy_numpy_nn): surrogate train/predict work without TensorFlow
- NEW `train --backend`, end-to-end train/predict test

## v1.4.0-py
- NEW 3D plots (idpy_3d), Streamlit dashboard (app_streamlit.py), Abaqus model-parameter generator (idpy_params)
- NEW CLI: draw3d, factor3d, params

## v1.3.0-py (upgrade)
- NEW pure-Python companion tools (no MATLAB / Abaqus needed): idpy_geometry, idpy_rules,
  idpy_factor, idpy_plot, idpy_sweep, idpy_cli
- NEW CLI: approach, dfroms, sweep, factor, draw
- NEW unit tests (test_idpy.py)
- Repo flattened for GitHub upload from a phone (no subfolders); example .mat files
  are prefixed `example_A1_...` etc.
- Original MATLAB toolbox v1.2.0 (Harry Coules, MIT) left unchanged.
