"""Directory layout of this repository.

DATA, RESULTS and FIGURES are part of the repository and are sufficient to
re-run every script that INDEX.md lists as runnable here.

MID_DIR is not part of the repository. It must point to a directory holding the
restricted MiD 2023 derivatives, that is od_pairs.csv with the exact survey
counts per city pair and, for the noise-floor estimate and for rebuilding the
feature tables, MiD2023_Regional_Wege_no_intra.csv and the city list
german_cities_100k_fix.xlsx. Set it through the environment variable of the
same name. INDEX.md marks the scripts that need it.
"""

import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parent
DATA = REPO / 'data'
RESULTS = REPO / 'results'
FIGURES = RESULTS / 'figures'
MODELS = CODE / 'models'
PIPELINE = CODE / 'pipeline'

MID_DIR = Path(os.environ.get('MID_DIR', REPO / 'mid_restricted'))


def add_modules_to_path():
    """Make the model and pipeline modules importable by plain module name."""
    for p in (MODELS, PIPELINE, CODE):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def require_mid(*names):
    """Stop with a readable message if a restricted input is missing."""
    missing = [n for n in names if not (MID_DIR / n).exists()]
    if missing:
        raise SystemExit(
            f"Missing restricted input(s) in {MID_DIR}: {', '.join(missing)}.\n"
            f"These derive from the MiD 2023 survey and are not redistributed "
            f"with this repository. Set the environment variable MID_DIR to a "
            f"directory that holds them; see README.md."
        )
