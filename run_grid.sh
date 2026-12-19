#!/bin/bash
# First run: creates a private Python environment in .venv. Then runs the Grid Search at low priority, with the Mac kept awake.
cd "$(dirname "$0")" || exit 1
if [ ! -f .venv/ready ]; then
    echo "First run: installing the Python packages ..."
    python3 -m venv .venv && .venv/bin/python -m pip install -q scikit-learn==1.7.2 pandas openpyxl matplotlib seaborn && touch .venv/ready || exit 1
fi
PYTHONWARNINGS=ignore exec nice -n 10 caffeinate -i .venv/bin/python run_grid_search.py "$@"
