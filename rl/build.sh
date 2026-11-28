#!/bin/bash
# Build the Python module `elastic_engine` (pybind11) into rl/.
# Run with the Python environment you train in, e.g.:
#   conda activate rl_env && ./rl/build.sh
set -e
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
OUT="rl/elastic_engine$($PY -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"

g++ -O3 -DNDEBUG -march=native -std=c++20 -shared -fPIC \
    $($PY -m pybind11 --includes) \
    -Iinclude -Iexternal \
    src/python_bindings.cpp -o "$OUT"

echo "Built $OUT"
