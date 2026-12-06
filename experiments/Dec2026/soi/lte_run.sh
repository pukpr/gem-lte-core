#!/usr/bin/env bash
set -euo pipefail
ulimit -s unlimited
cd "$(dirname "$0")"

if [ ! -e lt.exe ]; then
  ln -sf ../../Feb2026/enso_opt lt.exe
fi

export IIR_AR2=TRUE
export IMPULSE_BG=0.85086
export IMPULSE_SIN_POW=366.528369
export DLOD_REF=TRUE
export TREND=TRUE
export ACCEL=TRUE
export F9=1
export MATHIEU_ANN=TRUE
export REFINE_ANNF=TRUE
export WRIDGE=0.002
export POLY_N5_RIDGE=0.05
export NUMBER_OF_PROCESSORS="${NUMBER_OF_PROCESSORS:-4}"

if [ "${TEST_ONLY:-FALSE}" != "TRUE" ]; then
  TIMEOUT="${TIMEOUT:-45}" \
  REFINE=TRUE REFINE_ROUNDS=4 REFINE_ITERS=10 REFINE_LAM=0.02 \
  REFINE_ANCHOR_SEED=TRUE REFINE_HARM_SCREEN=TRUE \
  ./lt.exe
fi

REFINE=FALSE TEST_ONLY=TRUE TIMEOUT=0 ./lt.exe
