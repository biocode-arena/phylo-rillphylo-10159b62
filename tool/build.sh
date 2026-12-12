#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
tmp=$(mktemp ./rillphylo.XXXXXX)
trap 'rm -f -- "$tmp"' EXIT
g++ -std=c++17 -O3 -march=native -fopenmp -DNDEBUG main.cpp -o "$tmp"
chmod 755 "$tmp"
mv -f -- "$tmp" rillphylo
