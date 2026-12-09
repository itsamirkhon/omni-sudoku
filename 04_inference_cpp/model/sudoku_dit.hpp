#pragma once

#include "core/ops.hpp"
#include "core/tensor.hpp"
#include "model/sdif_loader.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace sdif {

inline constexpr int kNumCells = 81;
inline constexpr int kNumDigits = 9;
inline constexpr int kNumRules = 5;
inline constexpr int kNumEdgeChannels = 9;
inline constexpr int kContinuousInputDim = 19;

struct LinearWeights {
    const float* weight = nullptr;  // [out_features, in_features]
    const float* bias = nullptr;    // [out_features]
    AlignedBuffer<float> weight_t;  // Pre-transposed [in_features, out_features] for SIMD GEMM
};

struct DiTBlockWeights {
    const float* edge_bias_weight = nullptr;  // [n_heads, 9]
    const float* norm1_weight = nullptr;      // [d_model]
    LinearWeights qkv;                        // [3*d_model, d_model]
    LinearWeights proj;                       // [d_model, d_model]
    const float* norm2_weight = nullptr;      // [d_model]
    LinearWeights fc1;                        // [d_ff, d_model]
    LinearWeights fc2;                        // [d_model, d_ff]
    LinearWeights adaLN;                      // [6*d_model, d_model]
};

struct ForwardWorkspace {
    AlignedBuffer<float> h;            // [81, d_model]
    AlignedBuffer<float> h_norm;       // [81, d_model]
    AlignedBuffer<float> h_mod;        // [81, d_model]
    AlignedBuffer<float> qkv;          // [81, 3 * d_model]
    AlignedBuffer<float> q_head;       // [n_heads, 81, head_dim]
    AlignedBuffer<float> k_head;       // [n_heads, 81, head_dim]
    AlignedBuffer<float> k_head_t;     // [n_heads, head_dim, 81]
    AlignedBuffer<float> v_head;       // [n_heads, 81, head_dim]
    AlignedBuffer<float> attn_scores;  // [n_heads, 81, 81]
    AlignedBuffer<float> attn_probs;   // [n_heads, 81, 81]
    AlignedBuffer<float> ctx_head;     // [n_heads, 81, head_dim]
    AlignedBuffer<float> attn_cat;     // [81, d_model]
    AlignedBuffer<float> attn_out;     // [81, d_model]
    AlignedBuffer<float> ff_hidden;    // [81, d_ff]
    AlignedBuffer<float> ff_out;       // [81, d_model]
    AlignedBuffer<float> t_emb;        // [d_model]
    AlignedBuffer<float> t_mlp_h;      // [d_model]
    AlignedBuffer<float> t_mlp_out;    // [d_model]
    AlignedBuffer<float> r_mlp_h;      // [d_model]
    AlignedBuffer<float> r_mlp_out;    // [d_model]
    AlignedBuffer<float> cond_silu;    // [d_model]
    AlignedBuffer<float> mod6;         // [6 * d_model]
    AlignedBuffer<float> mod2;         // [2 * d_model]
    AlignedBuffer<float> edge_tensor;  // [9, 81, 81]

    void ensure(int d_model, int n_heads, int d_ff);
};

class SudokuDiT {
public:
    static SudokuDiT load(const std::string& sdif_path);
    static SudokuDiT from_archive(SdifArchive archive);

    const SdifConfig& config() const noexcept { return archive_.config; }
    ModelType model_type() const noexcept { return archive_.config.model_type; }

    // Masked forward pass: tokens[81] in 0..9 -> logits_out[81 * 9]
    void forward_masked(
        const int* tokens,
        float t,
        const std::array<std::uint8_t, kNumRules>& rule_mask,
        float* logits_out,
        ForwardWorkspace& ws,
        GemmMode gemm_mode = GemmMode::Optimized
    ) const;

    // Continuous forward pass: x_in[81 * 19] -> logits_out[81 * 9]
    void forward_continuous(
        const float* x_in,
        float t,
        const std::array<std::uint8_t, kNumRules>& rule_mask,
        float* logits_out,
        ForwardWorkspace& ws,
        GemmMode gemm_mode = GemmMode::Optimized
    ) const;

    // Convenience overloads allocating a temporary workspace.
    std::array<float, kNumCells * kNumDigits> forward_masked(
        const std::array<int, kNumCells>& tokens,
        float t,
        const std::array<std::uint8_t, kNumRules>& rule_mask,
        GemmMode gemm_mode = GemmMode::Optimized
    ) const;

    std::array<float, kNumCells * kNumDigits> forward_continuous(
        const float* x_in,
        float t,
        const std::array<std::uint8_t, kNumRules>& rule_mask,
        GemmMode gemm_mode = GemmMode::Optimized
    ) const;

private:
    void bind_weights();
    void run_backbone(
        float t,
        const std::array<std::uint8_t, kNumRules>& rule_mask,
        float* logits_out,
        ForwardWorkspace& ws,
        GemmMode gemm_mode
    ) const;

    SdifArchive archive_;
    const float* tok_emb_ = nullptr;   // [10, d_model] for masked
    LinearWeights in_proj_;            // [d_model, 19] for continuous
    const float* pos_emb_ = nullptr;   // [1, 81, d_model]
    LinearWeights time_mlp_0_;
    LinearWeights time_mlp_2_;
    LinearWeights rule_mlp_0_;
    LinearWeights rule_mlp_2_;
    std::vector<DiTBlockWeights> blocks_;
    const float* final_norm_weight_ = nullptr;
    LinearWeights final_adaLN_;
    LinearWeights head_;
};

}  // namespace sdif
