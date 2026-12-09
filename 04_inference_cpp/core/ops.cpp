#include "core/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#if SDIF_HAS_OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace sdif {

namespace {

// Parallelize GEMM when multiply-adds >= 1M (covers base d_model=192 proj/qkv/fc1/fc2,
// while avoiding thread-pool overhead on tiny d_model=64 smoke layers).
inline constexpr std::int64_t kOmpGemmThreshold = 1000000;

int compute_optimal_threads() noexcept {
#if SDIF_HAS_OPENMP
    // Respect explicit user override via OMP_NUM_THREADS.
    if (const char* env = std::getenv("OMP_NUM_THREADS"); env != nullptr && env[0] != '\0') {
        return std::max(1, omp_get_max_threads());
    }
    const int logical = std::max(1, omp_get_max_threads());
    // Avoid SMT oversubscription on hyperthreaded x86 CPUs (e.g. 6C/12T -> 6 threads).
    if (logical >= 8) {
        return std::max(1, logical / 2);
    }
    return logical;
#else
    return 1;
#endif
}

int optimal_threads() noexcept {
    static const int cached = compute_optimal_threads();
    return cached;
}

#if defined(__AVX512F__)

inline void microkernel_6x32_avx512(
    const float* __restrict A,
    const float* __restrict B,
    const float* __restrict bias,
    float* __restrict C,
    int i0,
    int rem_m,
    int j0,
    int N,
    int K
) {
    __m512 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (bias) {
        const __m512 b0 = _mm512_loadu_ps(bias + j0);
        const __m512 b1 = _mm512_loadu_ps(bias + j0 + 16);
        c00 = c10 = c20 = c30 = c40 = c50 = b0;
        c01 = c11 = c21 = c31 = c41 = c51 = b1;
    } else {
        const __m512 z = _mm512_setzero_ps();
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = z;
    }

    if (rem_m == 6) {
        const float* __restrict a0 = A + static_cast<std::size_t>(i0 + 0) * K;
        const float* __restrict a1 = A + static_cast<std::size_t>(i0 + 1) * K;
        const float* __restrict a2 = A + static_cast<std::size_t>(i0 + 2) * K;
        const float* __restrict a3 = A + static_cast<std::size_t>(i0 + 3) * K;
        const float* __restrict a4 = A + static_cast<std::size_t>(i0 + 4) * K;
        const float* __restrict a5 = A + static_cast<std::size_t>(i0 + 5) * K;

        for (int k = 0; k < K; ++k) {
            const float* __restrict brow = B + static_cast<std::size_t>(k) * N + j0;
            const __m512 bv0 = _mm512_loadu_ps(brow);
            const __m512 bv1 = _mm512_loadu_ps(brow + 16);

            const __m512 av0 = _mm512_set1_ps(a0[k]);
            c00 = _mm512_fmadd_ps(av0, bv0, c00);
            c01 = _mm512_fmadd_ps(av0, bv1, c01);

            const __m512 av1 = _mm512_set1_ps(a1[k]);
            c10 = _mm512_fmadd_ps(av1, bv0, c10);
            c11 = _mm512_fmadd_ps(av1, bv1, c11);

            const __m512 av2 = _mm512_set1_ps(a2[k]);
            c20 = _mm512_fmadd_ps(av2, bv0, c20);
            c21 = _mm512_fmadd_ps(av2, bv1, c21);

            const __m512 av3 = _mm512_set1_ps(a3[k]);
            c30 = _mm512_fmadd_ps(av3, bv0, c30);
            c31 = _mm512_fmadd_ps(av3, bv1, c31);

            const __m512 av4 = _mm512_set1_ps(a4[k]);
            c40 = _mm512_fmadd_ps(av4, bv0, c40);
            c41 = _mm512_fmadd_ps(av4, bv1, c41);

            const __m512 av5 = _mm512_set1_ps(a5[k]);
            c50 = _mm512_fmadd_ps(av5, bv0, c50);
            c51 = _mm512_fmadd_ps(av5, bv1, c51);
        }

        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 0) * N + j0, c00);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 0) * N + j0 + 16, c01);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 1) * N + j0, c10);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 1) * N + j0 + 16, c11);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 2) * N + j0, c20);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 2) * N + j0 + 16, c21);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 3) * N + j0, c30);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 3) * N + j0 + 16, c31);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 4) * N + j0, c40);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 4) * N + j0 + 16, c41);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 5) * N + j0, c50);
        _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + 5) * N + j0 + 16, c51);
    } else {
        __m512 acc0[6];
        __m512 acc1[6];
        for (int r = 0; r < rem_m; ++r) {
            acc0[r] = c00;
            acc1[r] = c01;
        }
        for (int k = 0; k < K; ++k) {
            const float* __restrict brow = B + static_cast<std::size_t>(k) * N + j0;
            const __m512 bv0 = _mm512_loadu_ps(brow);
            const __m512 bv1 = _mm512_loadu_ps(brow + 16);
            for (int r = 0; r < rem_m; ++r) {
                const __m512 av = _mm512_set1_ps(A[static_cast<std::size_t>(i0 + r) * K + k]);
                acc0[r] = _mm512_fmadd_ps(av, bv0, acc0[r]);
                acc1[r] = _mm512_fmadd_ps(av, bv1, acc1[r]);
            }
        }
        for (int r = 0; r < rem_m; ++r) {
            _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + r) * N + j0, acc0[r]);
            _mm512_storeu_ps(C + static_cast<std::size_t>(i0 + r) * N + j0 + 16, acc1[r]);
        }
    }
}

inline void microkernel_6x16_avx512_tail(
    const float* __restrict A,
    const float* __restrict B,
    const float* __restrict bias,
    float* __restrict C,
    int i0,
    int rem_m,
    int j0,
    int rem_n,
    int N,
    int K
) {
    const __mmask16 mask = static_cast<__mmask16>((rem_n >= 16) ? 0xFFFFu : ((1u << rem_n) - 1u));
    __m512 acc[6];
    const __m512 init = bias ? _mm512_maskz_loadu_ps(mask, bias + j0) : _mm512_setzero_ps();
    for (int r = 0; r < rem_m; ++r) acc[r] = init;

    for (int k = 0; k < K; ++k) {
        const __m512 bv = _mm512_maskz_loadu_ps(mask, B + static_cast<std::size_t>(k) * N + j0);
        for (int r = 0; r < rem_m; ++r) {
            const __m512 av = _mm512_set1_ps(A[static_cast<std::size_t>(i0 + r) * K + k]);
            acc[r] = _mm512_fmadd_ps(av, bv, acc[r]);
        }
    }
    for (int r = 0; r < rem_m; ++r) {
        _mm512_mask_storeu_ps(C + static_cast<std::size_t>(i0 + r) * N + j0, mask, acc[r]);
    }
}

#elif defined(__AVX2__) && defined(__FMA__)

inline void microkernel_6x16_avx2(
    const float* __restrict A,
    const float* __restrict B,
    const float* __restrict bias,
    float* __restrict C,
    int i0,
    int rem_m,
    int j0,
    int N,
    int K
) {
    __m256 acc0[6];
    __m256 acc1[6];
    const __m256 b0 = bias ? _mm256_loadu_ps(bias + j0) : _mm256_setzero_ps();
    const __m256 b1 = bias ? _mm256_loadu_ps(bias + j0 + 8) : _mm256_setzero_ps();
    for (int r = 0; r < rem_m; ++r) {
        acc0[r] = b0;
        acc1[r] = b1;
    }

    for (int k = 0; k < K; ++k) {
        const float* __restrict brow = B + static_cast<std::size_t>(k) * N + j0;
        const __m256 bv0 = _mm256_loadu_ps(brow);
        const __m256 bv1 = _mm256_loadu_ps(brow + 8);
        for (int r = 0; r < rem_m; ++r) {
            const __m256 av = _mm256_set1_ps(A[static_cast<std::size_t>(i0 + r) * K + k]);
            acc0[r] = _mm256_fmadd_ps(av, bv0, acc0[r]);
            acc1[r] = _mm256_fmadd_ps(av, bv1, acc1[r]);
        }
    }

    for (int r = 0; r < rem_m; ++r) {
        _mm256_storeu_ps(C + static_cast<std::size_t>(i0 + r) * N + j0, acc0[r]);
        _mm256_storeu_ps(C + static_cast<std::size_t>(i0 + r) * N + j0 + 8, acc1[r]);
    }
}

#endif

inline void microkernel_scalar_tile(
    const float* __restrict A,
    const float* __restrict B,
    const float* __restrict bias,
    float* __restrict C,
    int i0,
    int rem_m,
    int j0,
    int rem_n,
    int N,
    int K
) {
    alignas(64) float acc[6][32];
    for (int r = 0; r < rem_m; ++r) {
        for (int c = 0; c < rem_n; ++c) {
            acc[r][c] = bias ? bias[j0 + c] : 0.0f;
        }
    }
    for (int k = 0; k < K; ++k) {
        const float* __restrict brow = B + static_cast<std::size_t>(k) * N + j0;
        for (int r = 0; r < rem_m; ++r) {
            const float av = A[static_cast<std::size_t>(i0 + r) * K + k];
            for (int c = 0; c < rem_n; ++c) {
                acc[r][c] += av * brow[c];
            }
        }
    }
    for (int r = 0; r < rem_m; ++r) {
        float* __restrict crow = C + static_cast<std::size_t>(i0 + r) * N + j0;
        for (int c = 0; c < rem_n; ++c) {
            crow[c] = acc[r][c];
        }
    }
}

// Unified high-performance GEMM: C[M, N] = A[M, K] @ B[K, N] + (bias ? bias[N] : 0)
void gemm_nn_bias_simd_omp(
    const float* __restrict A,
    const float* __restrict B,
    const float* __restrict bias,
    float* __restrict C,
    int M,
    int N,
    int K
) {
    if (M == 1) {
        if (bias) {
            std::copy_n(bias, N, C);
        } else {
            std::fill_n(C, N, 0.0f);
        }
        for (int k = 0; k < K; ++k) {
            const float av = A[k];
            const float* __restrict brow = B + static_cast<std::size_t>(k) * N;
            for (int j = 0; j < N; ++j) {
                C[j] += av * brow[j];
            }
        }
        return;
    }

    constexpr int MR = 6;
#if defined(__AVX512F__)
    constexpr int NR = 32;
#else
    constexpr int NR = 16;
#endif

    const int n_m_tiles = (M + MR - 1) / MR;
    const int n_n_tiles = (N + NR - 1) / NR;
    const int total_tiles = n_m_tiles * n_n_tiles;

    const std::int64_t work =
        static_cast<std::int64_t>(M) * static_cast<std::int64_t>(N) * static_cast<std::int64_t>(K);
    const int n_threads = optimal_threads();
    const bool use_omp = has_openmp() && (n_threads > 1) && (work >= kOmpGemmThreshold) && (total_tiles >= 4);

#if SDIF_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (use_omp)
#endif
    for (int tile = 0; tile < total_tiles; ++tile) {
        const int mb = tile / n_n_tiles;
        const int nb = tile % n_n_tiles;
        const int i0 = mb * MR;
        const int j0 = nb * NR;
        const int rem_m = std::min(MR, M - i0);
        const int rem_n = std::min(NR, N - j0);

#if defined(__AVX512F__)
        if (rem_n == 32) {
            microkernel_6x32_avx512(A, B, bias, C, i0, rem_m, j0, N, K);
        } else if (rem_n > 16) {
            microkernel_6x16_avx512_tail(A, B, bias, C, i0, rem_m, j0, 16, N, K);
            microkernel_6x16_avx512_tail(A, B, bias, C, i0, rem_m, j0 + 16, rem_n - 16, N, K);
        } else {
            microkernel_6x16_avx512_tail(A, B, bias, C, i0, rem_m, j0, rem_n, N, K);
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (rem_n == 16) {
            microkernel_6x16_avx2(A, B, bias, C, i0, rem_m, j0, N, K);
        } else {
            microkernel_scalar_tile(A, B, bias, C, i0, rem_m, j0, rem_n, N, K);
        }
#else
        microkernel_scalar_tile(A, B, bias, C, i0, rem_m, j0, rem_n, N, K);
#endif
    }
}

}  // namespace

bool has_openmp() noexcept {
#if SDIF_HAS_OPENMP
    return true;
#else
    return false;
#endif
}

int get_num_threads() noexcept {
    return optimal_threads();
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + static_cast<std::size_t>(i) * K;
        float* c_row = C + static_cast<std::size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += a_row[k] * B[static_cast<std::size_t>(k) * N + j];
            }
            c_row[j] = acc;
        }
    }
}

void matmul_blocked_omp(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_nn_bias_simd_omp(A, B, nullptr, C, M, N, K);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
void linear_naive(
    const float* A,
    const float* W,
    const float* bias,
    float* C,
    int M,
    int N,
    int K
) {
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + static_cast<std::size_t>(i) * K;
        float* c_row = C + static_cast<std::size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            const float* w_row = W + static_cast<std::size_t>(j) * K;
            float acc = bias ? bias[j] : 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += a_row[k] * w_row[k];
            }
            c_row[j] = acc;
        }
    }
}

void linear_wt_blocked_omp(
    const float* A,
    const float* W_T,
    const float* bias,
    float* C,
    int M,
    int N,
    int K
) {
    gemm_nn_bias_simd_omp(A, W_T, bias, C, M, N, K);
}

void linear_blocked_omp(
    const float* A,
    const float* W,
    const float* bias,
    float* C,
    int M,
    int N,
    int K
) {
    std::vector<float> wt(static_cast<std::size_t>(K) * N);
    for (int j = 0; j < N; ++j) {
        const float* w_row = W + static_cast<std::size_t>(j) * K;
        for (int k = 0; k < K; ++k) {
            wt[static_cast<std::size_t>(k) * N + j] = w_row[k];
        }
    }
    gemm_nn_bias_simd_omp(A, wt.data(), bias, C, M, N, K);
}

void rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    int rows,
    int dim,
    float eps
) {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * dim;
        float* orow = out + static_cast<std::size_t>(r) * dim;
        float sum_sq = 0.0f;
        for (int d = 0; d < dim; ++d) {
            sum_sq += xr[d] * xr[d];
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq * inv_dim + eps);
        for (int d = 0; d < dim; ++d) {
            orow[d] = (xr[d] * inv_rms) * weight[d];
        }
    }
}

void silu(const float* x, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        out[i] = v / (1.0f + std::exp(-v));
    }
}

void silu_inplace(float* x, int n) {
    silu(x, x, n);
}

void gelu_tanh(const float* x, float* out, int n) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const int n_threads = optimal_threads();
    const bool use_omp = has_openmp() && (n_threads > 1) && (n >= 32768);
#if SDIF_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (use_omp)
#endif
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        out[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

void gelu_tanh_inplace(float* x, int n) {
    gelu_tanh(x, x, n);
}

void softmax_rows(const float* x, float* out, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * cols;
        float* orow = out + static_cast<std::size_t>(r) * cols;
        float max_v = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < cols; ++c) {
            if (xr[c] > max_v) {
                max_v = xr[c];
            }
        }
        if (!std::isfinite(max_v)) {
            const float uniform = 1.0f / static_cast<float>(cols);
            for (int c = 0; c < cols; ++c) {
                orow[c] = uniform;
            }
            continue;
        }
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float diff = xr[c] - max_v;
            const float e = (diff < -88.0f) ? 0.0f : std::exp(diff);
            orow[c] = e;
            sum += e;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(cols));
        for (int c = 0; c < cols; ++c) {
            orow[c] *= inv_sum;
        }
    }
}

void sinusoidal_time_embed(
    float t,
    float* out,
    int dim,
    float max_period,
    float time_scale
) {
    const int half = dim / 2;
    const float neg_log_max_period = -std::log(max_period);
    const float scaled_t = t * time_scale;
    const float inv_half = 1.0f / static_cast<float>(half);
    for (int i = 0; i < half; ++i) {
        const float freq = std::exp(neg_log_max_period * static_cast<float>(i) * inv_half);
        const float arg = scaled_t * freq;
        out[i] = std::cos(arg);
        out[half + i] = std::sin(arg);
    }
}

}  // namespace sdif
