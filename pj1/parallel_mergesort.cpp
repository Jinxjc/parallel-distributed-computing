/**
 * 并行归并排序（OpenMP）
 * 自实现：数据划分、局部排序、并行归并（归并树）与线程调度。
 *
 * 用法: parallel_mergesort.exe <N> <threads> [seed] [--check]
 */
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <random>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

/** 归并 a[L,M) 与 a[M,R) 到 tmp，再写回 a */
static void merge_segments(std::vector<int>& a, std::vector<int>& tmp,
                           int L, int M, int R) {
    int i = L, j = M, k = L;
    while (i < M && j < R) {
        if (a[i] <= a[j]) tmp[k++] = a[i++];
        else tmp[k++] = a[j++];
    }
    while (i < M) tmp[k++] = a[i++];
    while (j < R) tmp[k++] = a[j++];
    for (int t = L; t < R; ++t) a[t] = tmp[t];
}

/**
 * 1) 按线程数划分，各段局部 std::sort
 * 2) 自底向上两两并行归并，直到剩一段
 */
static void parallel_mergesort(std::vector<int>& a, int num_threads) {
    const int n = static_cast<int>(a.size());
    if (n <= 1) return;

    int parts = num_threads;
    if (parts < 1) parts = 1;
    if (parts > n) parts = n;
    omp_set_num_threads(parts);

    std::vector<int> tmp(n);
    std::vector<int> bounds(parts + 1);
    for (int t = 0; t <= parts; ++t) {
        bounds[t] = static_cast<int>((static_cast<long long>(n) * t) / parts);
    }

    #pragma omp parallel for schedule(static) num_threads(parts)
    for (int t = 0; t < parts; ++t) {
        std::sort(a.begin() + bounds[t], a.begin() + bounds[t + 1]);
    }

    int seg = parts;
    while (seg > 1) {
        const int pairs = seg / 2;
        #pragma omp parallel for schedule(static) num_threads(std::min(pairs, parts))
        for (int p = 0; p < pairs; ++p) {
            int L = bounds[2 * p];
            int M = bounds[2 * p + 1];
            int R = bounds[2 * p + 2];
            merge_segments(a, tmp, L, M, R);
        }

        std::vector<int> next;
        next.reserve(static_cast<size_t>(seg / 2 + 2));
        next.push_back(bounds[0]);
        for (int p = 0; p < pairs; ++p) {
            next.push_back(bounds[2 * p + 2]);
        }
        if (seg % 2 == 1) {
            // 最后一段未参与本轮归并，原样保留
            next.push_back(bounds[seg]);
        }
        bounds.swap(next);
        seg = static_cast<int>(bounds.size()) - 1;
    }
}

static bool identically_sorted(const std::vector<int>& a,
                               const std::vector<int>& b) {
    return a == b;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "Usage: %s <N> <threads> [seed] [--check]\n", argv[0]);
        return 1;
    }

    const int n = std::atoi(argv[1]);
    const int threads = std::atoi(argv[2]);
    uint32_t seed = 42;
    bool check = false;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check") == 0) check = true;
        else seed = static_cast<uint32_t>(std::strtoul(argv[i], nullptr, 10));
    }
    if (n <= 0 || threads <= 0) {
        std::fprintf(stderr, "N and threads must be positive\n");
        return 1;
    }

    std::vector<int> data(n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 1000000000);
    for (int i = 0; i < n; ++i) data[i] = dist(rng);

    std::vector<int> baseline;
    if (check) baseline = data;

    auto t0 = Clock::now();
    parallel_mergesort(data, threads);
    auto t1 = Clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    bool ok = std::is_sorted(data.begin(), data.end());
    if (check) {
        std::sort(baseline.begin(), baseline.end());
        ok = ok && identically_sorted(data, baseline);
    }

    std::printf("N=%d threads=%d time_ms=%.3f sorted=%s\n", n, threads, ms,
                ok ? "yes" : "NO");
    return ok ? 0 : 2;
}
