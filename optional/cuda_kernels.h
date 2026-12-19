#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H

#ifdef __cplusplus
extern "C" {
#endif

/* Select CUDA device <dev> for the calling MPI rank. Returns 0 on success. */
int cuda_init(int dev);

/*
 * Tiled GEMM, double precision, row-major:
 *   C (M x N) = A (M x K) * B (K x N)
 * Times the pure kernel (cudaEvent) into *kernel_ms_out and the whole
 * H2D + kernel + D2H round trip into *total_ms_out. Returns 0 on success.
 */
int cuda_mm(const double* A, const double* B, double* C,
            int M, int N, int K,
            double* kernel_ms_out, double* total_ms_out);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_KERNELS_H */
