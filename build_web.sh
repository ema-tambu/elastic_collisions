#!/bin/bash
# Compile the C++ engine to WebAssembly for the browser game in web/.
#
# Requires the Emscripten SDK (https://emscripten.org/docs/getting_started/downloads.html):
#   git clone https://github.com/emscripten-core/emsdk.git
#   cd emsdk && ./emsdk install latest && ./emsdk activate latest
#   source ./emsdk_env.sh
#
# Output: web/engine.js (wasm embedded, so index.html also works from file://).

set -e
cd "$(dirname "$0")"

if ! command -v em++ >/dev/null 2>&1; then
    echo "Error: em++ not found. Install the Emscripten SDK and run 'source emsdk_env.sh'."
    exit 1
fi

em++ src/wasm_bindings.cpp \
    -std=c++20 -O3 -DNDEBUG \
    -Iinclude -Iexternal \
    -lembind \
    -sMODULARIZE=1 -sEXPORT_NAME=createEngine \
    -sSINGLE_FILE=1 \
    -sALLOW_MEMORY_GROWTH=1 \
    -sENVIRONMENT=web,node \
    -o web/engine.js

echo "Built web/engine.js ($(du -h web/engine.js | cut -f1))"
