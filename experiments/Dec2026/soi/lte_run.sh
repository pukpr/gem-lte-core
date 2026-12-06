#!/usr/bin/env bash
set -euo pipefail
ulimit -s unlimited
cd "$(dirname "$0")"
if [ ! -e lt.exe ]; then ln -sf ../../Feb2026/enso_opt lt.exe; fi
export NUMBER_OF_PROCESSORS="${NUMBER_OF_PROCESSORS:-4}"
REFINE=FALSE TEST_ONLY=TRUE TIMEOUT=0 ./lt.exe
