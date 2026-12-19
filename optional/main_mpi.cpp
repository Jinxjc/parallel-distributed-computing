/*
 * MPI + CUDA heterogeneous matrix multiplication
 *   C (M x N) = A (M x K) * B (K x N), double precision, row-major.
 *
 * Self-written pieces:
 *   - CPU serial baseline (ikj, register-friendly) and optional OpenMP baseline
 *   - CUDA tiled GEMM kernel in cuda_kernels.cu (no cuBLAS)
 *   - MPI row/block partition: Bcast B, Scatterv A by rows, Gatherv C.
 *   - each MPI rank binds one GPU: rank r -> device (r % #devices).
 *
 * Modes:
 *   --check N    : compare MPI+CUDA result vs CPU serial reference,
 *                  print "ok=yes" / "ok=NO" with max abs error (rank 0).
 *   --bench N    : time CPU serial, CPU OpenMP, and MPI+CUDA (kernel, comm,
 *                  end-to-end) and print ONE machine-readable line (rank 0).
 */

#include <mpi.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "cuda_kernels.h"

/* ---- CPU baselines (self-written, no external BLAS) ---- */

static void mm_serial_ikj(const double* A, const double* B, double* C,
                          int M, int N, int K)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) C[(long)i * N + j] = 0.0;
        for (int k = 0; k < K; ++k) {
            double a = A[(long)i * K + k];
            const double* Brow = &B[(long)k * N];
            double* Crow = &C[(long)i * N];
            for (int j = 0; j < N; ++j)
                Crow[j] += a * Brow[j];
        }
    }
}

static void mm_omp(const double* A, const double* B, double* C,
                   int M, int N, int K)
{
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) C[(long)i * N + j] = 0.0;
        for (int k = 0; k < K; ++k) {
            double a = A[(long)i * K + k];
            const double* Brow = &B[(long)k * N];
            double* Crow = &C[(long)i * N];
            for (int j = 0; j < N; ++j)
                Crow[j] += a * Brow[j];
        }
    }
}

/* deterministic fill so --check is reproducible across ranks/runs */
static void fill_mat(double* X, long n, double seed)
{
    for (long i = 0; i < n; ++i)
        X[i] = fmod((double)(i + 1) * (seed * 1.6180339887) + 3.14159, 997.0) * 0.001;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    double t_total0 = MPI_Wtime();

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) {
        if (rank == 0)
            fprintf(stderr, "usage: %s --check N | --bench N\n", argv[0]);
        MPI_Finalize();
        return 2;
    }
    int mode = (strcmp(argv[1], "--check") == 0) ? 0 : 1;
    int N = atoi(argv[2]);

    const int M = N, K = N, Nn = N;

    /* bind GPU: rank r -> device (r % ndev) */
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    if (ndev <= 0) {
        if (rank == 0) fprintf(stderr, "no CUDA device\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int dev = rank % ndev;
    if (cuda_init(dev) != 0) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ---- row-block partition ---- */
    int base = M / size;
    int rem  = M % size;
    int myM  = base + (rank < rem ? 1 : 0);

    std::vector<int> counts(size), displs(size);
    int off = 0;
    for (int r = 0; r < size; ++r) {
        int m = base + (r < rem ? 1 : 0);
        counts[r] = m * Nn;   /* doubles per rank */
        displs[r] = off;
        off += m * Nn;
    }

    /* ---- allocate ---- */
    double* A_full = (rank == 0) ? (double*)malloc((size_t)M * K * sizeof(double)) : NULL;
    double* B_full = (double*)malloc((size_t)K * Nn * sizeof(double));
    double* C_full = (rank == 0) ? (double*)malloc((size_t)M * Nn * sizeof(double)) : NULL;
    double* A_local = (double*)malloc((size_t)myM * K * sizeof(double));
    double* C_local = (double*)malloc((size_t)myM * Nn * sizeof(double));

    if (rank == 0) {
        fill_mat(A_full, (long)M * K, 1.0);
        fill_mat(B_full, (long)K * Nn, 2.0);
    }

    /* ---- CPU reference (rank 0 only, serial + OpenMP) ---- */
    double cpu_serial_ms = -1.0, cpu_omp_ms = -1.0;
    int omp_threads = 1;
#ifdef _OPENMP
    omp_threads = omp_get_max_threads();
#endif
    if (rank == 0 && mode == 1) {
        double* C_ref = (double*)malloc((size_t)M * Nn * sizeof(double));
        double t0 = MPI_Wtime();
        mm_serial_ikj(A_full, B_full, C_ref, M, Nn, K);
        cpu_serial_ms = (MPI_Wtime() - t0) * 1000.0;
        t0 = MPI_Wtime();
        mm_omp(A_full, B_full, C_ref, M, Nn, K);
        cpu_omp_ms = (MPI_Wtime() - t0) * 1000.0;
        free(C_ref);
    }

    /* ---- distributed compute: Bcast B, Scatterv A, GPU GEMM, Gatherv C ----
     * First iteration is an (untimed) warm-up so MPI collective setup and the
     * first kernel launch do not pollute the measurement; report min over the
     * remaining timed iterations (shared GPUs make per-run noise). */
    double comm_ms = 0.0, kernel_ms = 0.0, total_ms = 0.0, e2e_ms = 0.0;
    const int REP = 4;   /* 1 warm-up + 3 timed */

    for (int it = 0; it < REP; ++it) {
        double t0 = MPI_Wtime();
        MPI_Bcast(B_full, (int)((size_t)K * Nn), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(A_full, counts.data(), displs.data(), MPI_DOUBLE,
                     A_local, myM * K, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t_comm1 = MPI_Wtime();

        double km = 0.0, tm = 0.0;
        if (cuda_mm(A_local, B_full, C_local, myM, Nn, K, &km, &tm) != 0) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        double t_comm2 = MPI_Wtime();

        MPI_Gatherv(C_local, myM * Nn, MPI_DOUBLE,
                    C_full, counts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
        double t_end = MPI_Wtime();

        if (it == 0) continue;   /* warm-up */

        double cm = ((t_comm1 - t0) + (t_end - t_comm2)) * 1000.0;
        double ee = (t_end - t0) * 1000.0;
        if (it == 1 || cm < comm_ms)      comm_ms   = cm;
        if (it == 1 || ee < e2e_ms)       e2e_ms    = ee;
        if (it == 1 || km < kernel_ms)    kernel_ms = km;
        if (it == 1 || tm < total_ms)     total_ms  = tm;
    }

    /* ---- correctness check vs CPU ---- */
    if (mode == 0 && rank == 0) {
        double* C_ref = (double*)malloc((size_t)M * Nn * sizeof(double));
        mm_serial_ikj(A_full, B_full, C_ref, M, Nn, K);
        double maxerr = 0.0;
        for (long i = 0; i < (long)M * Nn; ++i) {
            double e = fabs(C_full[i] - C_ref[i]);
            if (e > maxerr) maxerr = e;
        }
        printf("check N=%d procs=%d ok=%s max_abs_err=%.6e\n",
               N, size, (maxerr < 1e-6) ? "yes" : "NO", maxerr);
        free(C_ref);
    }

    /* ---- benchmark report (rank 0) ---- */
    if (mode == 1 && rank == 0) {
        printf("BENCH N=%d procs=%d cpu_serial_ms=%.3f cpu_omp_ms=%.3f omp_threads=%d "
               "kernel_ms=%.3f single_gpu_total_ms=%.3f comm_ms=%.3f e2e_ms=%.3f\n",
               N, size, cpu_serial_ms, cpu_omp_ms, omp_threads,
               kernel_ms, total_ms, comm_ms, e2e_ms);
    }

    (void)t_total0;

    free(A_full);
    free(B_full);
    free(C_full);
    free(A_local);
    free(C_local);

    MPI_Finalize();
    return 0;
}