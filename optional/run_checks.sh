#!/usr/bin/env bash
# Correctness checks: MPI+CUDA result vs self-written CPU serial reference.
# Run on the server under /data/xyh/pj-optional-mpi-cuda-mm/.
set -euo pipefail

MPI=/data/xyh/conda_envs/opt_mpi
export PATH="$MPI/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$MPI/lib:/usr/local/cuda-12.8/lib64"

BIN=./mpi_cuda_mm

echo "# correctness check: MPI+CUDA vs CPU serial reference (self-written ikj)"
echo "# tolerance: max_abs_err < 1e-6  => ok=yes"
for n in 256 512 1024 2048; do
  for p in 1 2 4; do
    "$MPI/bin/mpirun" -np "$p" "$BIN" --check "$n"
  done
done