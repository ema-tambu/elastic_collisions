#!/bin/bash

set -e

if [ -z "$1" ]; then
    echo "Error: No configuration file provided."
    echo "Usage: ./run_pipeline.sh <path_to_config.ini>"
    exit 1
fi

CONFIG_FILE=$1

echo "=== Checking build directory ==="
if [ ! -d "build" ]; then
  mkdir build
fi
cd build

echo "=== Running CMake & Make ==="
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)

cd ..

echo "=== Running Simulation ==="
time ./build/collision_engine $CONFIG_FILE

echo "=== Running Python Post-Processing ==="
# Point to the scripts folder
time python3 scripts/postprocessing.py $CONFIG_FILE

echo "=== Simulation Completed ==="
