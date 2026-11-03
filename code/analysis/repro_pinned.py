"""
Pinned reproduction attempt of the ENSEMBLE OPTIMIZATION EXPERIMENT.

Runs main_extended.run_ensemble_optimization_experiment() unchanged in an
environment whose library versions match the original .venv exactly
(see the version block printed at the end). No model logic is modified.

Interpreter note: the original .venv was built with CPython 3.13.3; no 3.13 is
available on this machine, so the libraries are pinned on CPython 3.11.9. The
run therefore isolates the LIBRARY-version effect, not the interpreter effect.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import add_modules_to_path
add_modules_to_path()

import numpy as np
import main_extended

MODELS = ['Gravity_extended', 'Gravity Interaction', 'XGBoost',
          'Random Forest', 'Gaussian Process']

# Reference values
PAPER_W = {'XGBoost': 0.4265, 'Random Forest': 0.3270,
           'Gravity Interaction': 0.1421, 'Gravity_extended': 0.0779,
           'Gaussian Process': 0.0265}
PAPER_ENS = 0.5537
RUN1_W = {'Gravity_extended': 0.0993, 'Gravity Interaction': 0.1394,
          'XGBoost': 0.5736, 'Random Forest': 0.1588, 'Gaussian Process': 0.0289}
RUN1_ENS = 0.5513
RUN1_R2 = {'Gravity_extended': 0.4789, 'Gravity Interaction': 0.4824,
           'XGBoost': 0.5379, 'Random Forest': 0.5252, 'Gaussian Process': 0.4312}


def main():
    t0 = time.time()
    print("=" * 78)
    print("PINNED REPRODUCTION - ENSEMBLE OPTIMIZATION EXPERIMENT")
    print("=" * 78)
    print(__doc__.strip())
    print()

    weights, scores = main_extended.run_ensemble_optimization_experiment()
    elapsed = time.time() - t0

    w = dict(zip(MODELS, [float(x) for x in weights]))
    ens = float(scores['Ensemble'])

    print("\n" + "=" * 78)
    print("COMPARISON")
    print("=" * 78)
    print(f"{'Quantity':24s} {'Paper':>9s} {'1st run':>9s} {'pinned':>9s} "
          f"{'d(paper)':>10s} {'d(1st run)':>11s}")
    print("-" * 78)
    print(f"{'Ensemble Log-R2':24s} {PAPER_ENS:9.4f} {RUN1_ENS:9.4f} {ens:9.4f} "
          f"{ens - PAPER_ENS:+10.4f} {ens - RUN1_ENS:+11.4f}")
    print("-" * 78)
    print("Ensemble weights:")
    for m in ['XGBoost', 'Random Forest', 'Gravity Interaction',
              'Gravity_extended', 'Gaussian Process']:
        print(f"  {m:22s} {PAPER_W[m]:9.4f} {RUN1_W[m]:9.4f} {w[m]:9.4f} "
              f"{w[m] - PAPER_W[m]:+10.4f} {w[m] - RUN1_W[m]:+11.4f}")
    print(f"  {'SUM':22s} {sum(PAPER_W.values()):9.4f} {sum(RUN1_W.values()):9.4f} "
          f"{sum(w.values()):9.4f}")
    print("-" * 78)
    print("Individual model Log-R2 (paper does not report these for this experiment):")
    for m in MODELS:
        r2 = float(scores[m])
        print(f"  {m:22s} {'-':>9s} {RUN1_R2[m]:9.4f} {r2:9.4f} "
              f"{'-':>10s} {r2 - RUN1_R2[m]:+11.4f}")

    print("\n" + "=" * 78)
    print("VERSION BLOCK")
    print("=" * 78)
    import sklearn, scipy, pandas, xgboost, joblib, threadpoolctl
    target = {'xgboost': '3.1.3', 'scikit-learn': '1.8.0', 'numpy': '2.4.1',
              'pandas': '3.0.0', 'scipy': '1.17.0', 'joblib': '1.5.3',
              'threadpoolctl': '3.6.0'}
    actual = {'xgboost': xgboost.__version__, 'scikit-learn': sklearn.__version__,
              'numpy': np.__version__, 'pandas': pandas.__version__,
              'scipy': scipy.__version__, 'joblib': joblib.__version__,
              'threadpoolctl': threadpoolctl.__version__}
    print(f"  {'package':16s} {'target':12s} {'actual':12s} match")
    for k, v in target.items():
        print(f"  {k:16s} {v:12s} {actual[k]:12s} {'OK' if actual[k] == v else 'MISMATCH'}")
    print(f"\n  CPython target : 3.13.3  (the original .venv/pyvenv.cfg)")
    print(f"  CPython actual : {sys.version.split()[0]}  "
          f"<-- DEVIATION, no 3.13 available on this machine")
    print(f"\nRuntime: {elapsed / 60:.1f} min")


if __name__ == '__main__':
    main()
