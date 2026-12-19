#include <cuda_runtime.h>
#include <stdio.h>
#include "cuda_kernels.h"

#define TILE 32

/* Self-written tiled GEMM kernel (no cuBLAS): one thread block computes a
 * TILE x TILE tile of C using shared-memory tiles of A and B. */
__global__ void gemm_tiled(const double* __restrict__ A,
                           const double* __restrict__ B,
                           double* __restrict__ C,
                           int M, int N, int K)
{
    int bx = blockIdx.x;   /* column tile (over N) */
    int by = blockIdx.y;   /* row tile (over M)    */
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * TILE + ty;   /* global row of C / A */
    int col = bx * TILE + tx;   /* global col of C / B */

    __shared__ double As[TILE][TILE];
    __shared__ double Bs[TILE][TILE];

    double acc = 0.0;

    for (int kk = 0; kk < K; kk += TILE) {
        /* load tile of A: A[row][kk + tx] */
        if (row < M && (kk + tx) < K)
            As[ty][tx] = A[(long)row * K + (kk + tx)];
        else
            As[ty][tx] = 0.0;

        /* load tile of B: B[kk + ty][col] */
        if ((kk + ty) < K && col < N)
            Bs[ty][tx] = B[(long)(kk + ty) * N + col];
        else
            Bs[ty][tx] = 0.0;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];

        __syncthreads();
    }

    if (row < M && col < N)
        C[(long)row * N + col] = acc;
}

int cuda_init(int dev)
{
    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess) {
        fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(e));
        return -1;
    }
    if (ndev == 0) {
        fprintf(stderr, "no CUDA device\n");
        return -1;
    }
    int d = dev % ndev;
    e = cudaSetDevice(d);
    if (e != cudaSuccess) {
        fprintf(stderr, "cudaSetDevice(%d) failed: %s\n", d, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

int cuda_mm(const double* A, const double* B, double* C,
            int M, int N, int K,
            double* kernel_ms_out, double* total_ms_out)
{
    *kernel_ms_out = 0.0;
    *total_ms_out = 0.0;

    if (M <= 0 || N <= 0 || K <= 0) {
        return 0;
    }

    double *dA = NULL, *dB = NULL, *dC = NULL;
    cudaEvent_t ev_total0 = NULL, ev_k0 = NULL, ev_k1 = NULL, ev_total1 = NULL;
    dim3 block, grid;
    size_t szA = (size_t)M * K * sizeof(double);
    size_t szB = (size_t)K * N * sizeof(double);
    size_t szC = (size_t)M * N * sizeof(double);

    cudaError_t e = cudaSuccess;

    /* one-time device allocations (excluded from timing) */
    e = cudaMalloc((void**)&dA, szA);
    if (e != cudaSuccess) goto fail;
    e = cudaMalloc((void**)&dB, szB);
    if (e != cudaSuccess) goto fail;
    e = cudaMalloc((void**)&dC, szC);
    if (e != cudaSuccess) goto fail;

    cudaEventCreate(&ev_total0);
    cudaEventCreate(&ev_k0);
    cudaEventCreate(&ev_k1);
    cudaEventCreate(&ev_total1);

    cudaEventRecord(ev_total0);                 /* H2D + kernel + D2H start */
    cudaMemcpy(dA, A, szA, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, szB, cudaMemcpyHostToDevice);

    block = dim3(TILE, TILE);
    grid  = dim3((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    cudaEventRecord(ev_k0);                     /* kernel start */
    gemm_tiled<<<grid, block>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(ev_k1);                     /* kernel end */
    cudaMemcpy(C, dC, szC, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev_total1);                 /* total end */
    cudaEventSynchronize(ev_total1);

    e = cudaGetLastError();
    if (e != cudaSuccess) goto fail;

    {
        float kt = 0.0f, tt = 0.0f;
        cudaEventElapsedTime(&kt, ev_k0, ev_k1);
        cudaEventElapsedTime(&tt, ev_total0, ev_total1);
        *kernel_ms_out = (double)kt;
        *total_ms_out  = (double)tt;
    }

    cudaEventDestroy(ev_total0);
    cudaEventDestroy(ev_k0);
    cudaEventDestroy(ev_k1);
    cudaEventDestroy(ev_total1);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return 0;

fail:
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e));
    if (ev_total0) cudaEventDestroy(ev_total0);
    if (ev_k0) cudaEventDestroy(ev_k0);
    if (ev_k1) cudaEventDestroy(ev_k1);
    if (ev_total1) cudaEventDestroy(ev_total1);
    if (dA) cudaFree(dA);
    if (dB) cudaFree(dB);
    if (dC) cudaFree(dC);
    return -1;
}