#!/bin/bash
set -euo pipefail
SIFRA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export SIFRA_ROOT
export SIFRA_DATA_ROOT="${SIFRA_DATA_ROOT:-${SIFRA_ROOT}/data}"
export SIFRA_PYTHON="${SIFRA_PYTHON:-python}"
export PYTHONPATH="${SIFRA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
