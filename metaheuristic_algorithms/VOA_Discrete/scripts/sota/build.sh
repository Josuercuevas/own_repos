#!/bin/bash
# Download and build the specialised state-of-the-art solvers used as references:
#   HGS-CVRP (Vidal 2022, MIT licence)  https://github.com/vidalt/HGS-CVRP
#   LKH-3    (Helsgaun 2017, academic use) http://webhotel4.ruc.dk/~keld/research/LKH-3/
# They are not redistributed with this repository; this script fetches pinned versions into
# external/ (git-ignored). Requires a C/C++ compiler and make.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXT="$ROOT/external"
mkdir -p "$EXT"
cd "$EXT"
HGS_COMMIT="${HGS_COMMIT:-main}"
if [ ! -x hgs/hgs ]; then
  curl -sfL -o hgs.zip "https://codeload.github.com/vidalt/HGS-CVRP/zip/refs/heads/$HGS_COMMIT"
  rm -rf hgs-src && mkdir hgs-src && (cd hgs-src && unzip -q ../hgs.zip)
  mkdir -p hgs
  c++ -O3 -std=c++17 -o hgs/hgs hgs-src/*/Program/*.cpp
fi
LKH_VERSION="${LKH_VERSION:-3.0.13}"
if [ ! -x lkh/LKH ]; then
  curl -sfL -o lkh.tgz "http://webhotel4.ruc.dk/~keld/research/LKH-3/LKH-$LKH_VERSION.tgz"
  rm -rf lkh-src && mkdir lkh-src && tar -xzf lkh.tgz -C lkh-src
  make -C lkh-src/LKH-$LKH_VERSION >/dev/null
  mkdir -p lkh && cp lkh-src/LKH-$LKH_VERSION/LKH lkh/LKH
fi
echo "HGS: $EXT/hgs/hgs"
echo "LKH: $EXT/lkh/LKH"
