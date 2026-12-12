#!/bin/bash
set -e

# ===== environment =====
module load apptainer/1.3.5

export PYTHONUSERBASE=/pip_user
export PIP_CACHE_DIR=/pip_cache

CONTAINER=""
PROJECT=/GTSFRec/main.py

# ===== run =====
apptainer exec --nv \
  -B "" \
  ${CONTAINER} \
  python ${PROJECT} "$@"
