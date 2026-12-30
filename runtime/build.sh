#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-build}
mkdir -p "$out"
export CRAYPE_LINK_TYPE=dynamic
echo "Building MPI and projection libraries in $out"
"${MPI_CC:-cc}" -O2 -shared -fPIC -Wl,-z,defs wire.c -o "$out/wire.so"
"${CXX:-g++}" -std=c++17 -O3 -march=native -funroll-loops -fno-fast-math -ffp-contract=off -fPIC -shared -fopenmp \
  directional_9x9.cpp miphys_directional_native_v146.cpp geometry.cpp response.cpp rate_support.cpp fly_effects.cpp -o "$out/miphys_osem.so"
if [[ -f miphys_saved_timing_v311.cpp ]]; then
  "${CXX:-g++}" -std=c++17 -O3 -fno-fast-math -ffp-contract=off -fPIC -shared -fopenmp \
    tof_apply.cpp miphys_saved_timing_v311.cpp -o "$out/tof311.so"
fi
