#!/usr/bin/env bash
# j018b job entry on the fixed official OTDF (upstream 92099c9; OTDF-VQ, co-teaching, read-only policy diagnostics). Executed by the relay in
# ~/auto_jobs/<job>/code/ with the conda environment activated and CUDA_VISIBLE_DEVICES set to one GPU.
# Writes only inside this job's folder; reads the shared data read-only. Non-zero exit code on failure.
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$here/outputs"
: "${CONDA_PREFIX:?conda environment not activated}"
echo "[combo_a_v2b] job=${AUTO_JOB_ID:-local} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco210/mujoco210"
export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$MUJOCO_PY_MUJOCO_PATH/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_PY_FORCE_CPU=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=20261209 CUBLAS_WORKSPACE_CONFIG=:4096:8
# scrub the home directory, user name and host name from what this job prints (outputs/stdout.txt is retrieved)
user="${USER:-$(id -un 2>/dev/null || true)}"
host="$(hostname 2>/dev/null || true)"
filt=(-e "s#${HOME}#~#g")
[ "${#user}" -ge 3 ] && filt+=(-e "s#${user}#<USER>#g")
[ "${#host}" -ge 3 ] && filt+=(-e "s#${host}#<HOST>#g")
set +e
python -u -B "$here/launcher.py" 2>&1 | sed -u "${filt[@]}" | tee "$here/outputs/stdout.txt"
rc=${PIPESTATUS[0]}
set -e
echo "[combo_a_v2b] exit code $rc"
exit "$rc"
