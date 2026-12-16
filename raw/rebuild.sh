#!/bin/sh
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
clang++ -std=c++17 -O3 -dynamiclib spill.cpp -o spill.dylib
"$PYTHON" noodle_size.py
"$PYTHON" spill.py
"$PYTHON" clearance.py
"$PYTHON" runoff.py
"$PYTHON" drainage.py
BAKE=1 "$PYTHON" pour.py
ONLY_SAVE=1 SAVE_STILL=1 FRAMES=0 DETAIL=1 "$PYTHON" pour.py
"$PYTHON" export.py
