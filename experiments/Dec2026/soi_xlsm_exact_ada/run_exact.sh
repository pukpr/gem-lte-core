#!/usr/bin/env bash
set -euo pipefail
ulimit -s unlimited
MEEUS_EPHEM_FILE=ephem_soi.csv TEST_ONLY=TRUE NUMBER_OF_PROCESSORS=1 TIMEOUT=10 ./lt.exe
