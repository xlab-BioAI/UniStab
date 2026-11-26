#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install 'pip==24.0' 'setuptools==69.5.1' 'wheel==0.43.0'
python -m pip install -c requirements.lock 'torch==2.2.2' --index-url https://download.pytorch.org/whl/cu121
python -m pip install -c requirements.lock '.[dev]'
python scripts/install_openfold.py
python -m pip check
