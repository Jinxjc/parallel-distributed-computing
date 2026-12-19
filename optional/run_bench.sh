#!/usr/bin/env bash
# Benchmark + correctness driver (run on the server under /data/xyh/...).
# Writes results_opt.csv in the current directory.
set -euo pipefail

MPI=/data/xyh/conda_envs/opt_mpi
export PATH="$MPI/bin:$PATH"
export LD_LIBRARY_PATH="$MPI/lib:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

MPIRUN="$MPI/bin/mpirun"
BIN=./mpi_cuda_mm

# allow local mpirun slots on this machine
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

Ns=(512 1024 2048)
PROCS=(1 2 4)

CSV=results_opt.csv

{
  echo "# MPI+CUDA heterogeneous matrix multiplication benchmark (course optional sample)"
  echo "# timing scope:"
  echo "#   cpu_serial_ms = self-written serial (ikj) baseline, full MxNxK, rank 0, wall ms"
  echo "#   cpu_omp_ms    = OpenMP baseline (OMP_NUM_THREADS threads), full MxNxK, wall ms"
  echo "#   kernel_ms     = self-written CUDA tiled GEMM kernel only (cudaEvent), rank 0's sub-block"
  echo "#   single_gpu_total_ms = H2D + kernel + D2H on one GPU (full matrix when procs=1)"
  echo "#   comm_ms       = MPI Bcast(B)+Scatterv(A) + Gatherv(C) wall ms (rank 0 scope)"
  echo "#   e2e_ms        = MPI+CUDA end-to-end: comm + kernel + comm, includes communication"
  echo "# NOTE: GPUs are shared with other tenants (see nvidia-smi); timings may fluctuate."
  echo "N,mpi_procs,cpu_serial_ms,cpu_omp_ms,omp_threads,kernel_ms,single_gpu_total_ms,comm_ms,e2e_ms"
} > "$CSV"

for N in "${Ns[@]}"; do
  for P in "${PROCS[@]}"; do
    # one mpirun per (N,procs); the program itself does warm-up + min-of-3.
    out=$("$MPIRUN" --allow-run-as-root -np "$P" "$BIN" --bench "$N" 2>/dev/null | grep '^BENCH ')
    # parse the numeric fields robustly
    csv_s=$(echo "$out" | sed -n 's/.*cpu_serial_ms=\([0-9.]*\).*/\1/p')
    csv_o=$(echo "$out" | sed -n 's/.*cpu_omp_ms=\([0-9.]*\).*/\1/p')
    ompthr=$(echo "$out" | sed -n 's/.*omp_threads=\([0-9]*\).*/\1/p')
    k=$(echo "$out" | sed -n 's/.*kernel_ms=\([0-9.]*\).*/\1/p')
    sg=$(echo "$out" | sed -n 's/.*single_gpu_total_ms=\([0-9.]*\).*/\1/p')
    cm=$(echo "$out" | sed -n 's/.*comm_ms=\([0-9.]*\).*/\1/p')
    ee=$(echo "$out" | sed -n 's/.*e2e_ms=\([0-9.]*\).*/\1/p')
    echo "$N,$P,$csv_s,$csv_o,$ompthr,$k,$sg,$cm,$ee" >> "$CSV"
    echo "done N=$N procs=$P"
  done
done

echo "wrote $CSV"