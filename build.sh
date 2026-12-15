#!/usr/bin/env bash
# Builds the simulator library (Linux). Needs CUDA Toolkit 12.x, CMake, a C++17 compiler.
set -e
cd "$(dirname "$0")"
cmake -S sim -B build -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build -j
echo "built: $(pwd)/bathysphere/lib"
