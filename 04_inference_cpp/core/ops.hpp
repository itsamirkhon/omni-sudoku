#pragma once

#include <cstddef>

namespace sdif {

enum class GemmMode {
    Optimized,
    Naive,
};

bool has_openmp() noexcept;
int get_num_threads() noexcept;

// C[M, N] = A[M, K] @ B[K, N]
void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K);
void matmul_blocked_omp(const float* A, const float* B, float* C, int M, int N, int K);

// Linear projection: C[M, N] = A[M, K] @ W^T[K, N] + bias[N]  (W is stored row-major [N, K])
void linear_naive(
    const float* A,
    const float* W,
    const float* bias,
    float* C,
    int M,
    int N,
    int K
);

void linear_blocked_omp(
    const float* A,
    const float* W,
    const float* bias,
    float* C,
    int M,
    int N,
    int K
);

// Fast linear projection using pre-transposed W_T[K, N] (row-major):
// C[M, N] = A[M, K] @ W_T[K, N] + bias[N]
void linear_wt_blocked_omp(
    const float* A,
    const float* W_T,
    const float* bias,
    float* C,
    int M,
    int N,
    int K
);

inline void linear(
    const float* A,
    const float* W,
    const float* bias,
    float* C,
    int M,
    int N,
    int K,
    GemmMode mode
) {
    if (mode == GemmMode::Naive) {
        linear_naive(A, W, bias, C, M, N, K);
    } else {
        linear_blocked_omp(A, W, bias, C, M, N, K);
    }
}

inline void linear_with_wt(
    const float* A,
    const float* W,
    const float* W_T,
    const float* bias,
    float* C,
    int M,
    int N,
    int K,
    GemmMode mode
) {
    if (mode == GemmMode::Naive) {
        linear_naive(A, W, bias, C, M, N, K);
    } else {
        linear_wt_blocked_omp(A, W_T, bias, C, M, N, K);
    }
}

void rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    int rows,
    int dim,
    float eps = 1e-6f
);

void silu(const float* x, float* out, int n);
void silu_inplace(float* x, int n);

void gelu_tanh(const float* x, float* out, int n);
void gelu_tanh_inplace(float* x, int n);

void softmax_rows(const float* x, float* out, int rows, int cols);

void sinusoidal_time_embed(
    float t,
    float* out,
    int dim,
    float max_period = 10000.0f,
    float time_scale = 1000.0f
);

}  // namespace sdif
