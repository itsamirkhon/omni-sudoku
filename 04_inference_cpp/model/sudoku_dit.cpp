#include "model/sudoku_dit.hpp"

#include "diffusion/rules.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace sdif {

namespace {

void modulate(
    const float* __restrict x,
    const float* __restrict shift,
    const float* __restrict scale,
    float* __restrict out,
    int rows,
    int dim
) {
    for (int r = 0; r < rows; ++r) {
        const float* __restrict xr = x + static_cast<std::size_t>(r) * dim;
        float* __restrict orow = out + static_cast<std::size_t>(r) * dim;
        for (int d = 0; d < dim; ++d) {
            orow[d] = xr[d] * (1.0f + scale[d]) + shift[d];
        }
    }
}

void add_gated_residual(
    float* __restrict x,
    const float* __restrict delta,
    const float* __restrict gate,
    int rows,
    int dim
) {
    for (int r = 0; r < rows; ++r) {
        float* __restrict xr = x + static_cast<std::size_t>(r) * dim;
        const float* __restrict dr = delta + static_cast<std::size_t>(r) * dim;
        for (int d = 0; d < dim; ++d) {
            xr[d] += gate[d] * dr[d];
        }
    }
}

AlignedBuffer<float> transpose_2d(const float* src, int rows, int cols) {
    AlignedBuffer<float> dst(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        const float* sr = src + static_cast<std::size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            dst[static_cast<std::size_t>(c) * rows + r] = sr[c];
        }
    }
    return dst;
}

}  // namespace

void ForwardWorkspace::ensure(int d_model, int n_heads, int d_ff) {
    const int head_dim = d_model / n_heads;
    if (h.size() != static_cast<std::size_t>(kNumCells * d_model)) {
        h.resize(static_cast<std::size_t>(kNumCells * d_model));
        h_norm.resize(static_cast<std::size_t>(kNumCells * d_model));
        h_mod.resize(static_cast<std::size_t>(kNumCells * d_model));
        qkv.resize(static_cast<std::size_t>(kNumCells * 3 * d_model));
        attn_cat.resize(static_cast<std::size_t>(kNumCells * d_model));
        attn_out.resize(static_cast<std::size_t>(kNumCells * d_model));
        ff_out.resize(static_cast<std::size_t>(kNumCells * d_model));
        t_emb.resize(static_cast<std::size_t>(d_model));
        t_mlp_h.resize(static_cast<std::size_t>(d_model));
        t_mlp_out.resize(static_cast<std::size_t>(d_model));
        r_mlp_h.resize(static_cast<std::size_t>(d_model));
        r_mlp_out.resize(static_cast<std::size_t>(d_model));
        cond_silu.resize(static_cast<std::size_t>(d_model));
        mod6.resize(static_cast<std::size_t>(6 * d_model));
        mod2.resize(static_cast<std::size_t>(2 * d_model));
    }
    if (q_head.size() != static_cast<std::size_t>(n_heads * kNumCells * head_dim)) {
        q_head.resize(static_cast<std::size_t>(n_heads * kNumCells * head_dim));
        k_head.resize(static_cast<std::size_t>(n_heads * kNumCells * head_dim));
        k_head_t.resize(static_cast<std::size_t>(n_heads * head_dim * kNumCells));
        v_head.resize(static_cast<std::size_t>(n_heads * kNumCells * head_dim));
        ctx_head.resize(static_cast<std::size_t>(n_heads * kNumCells * head_dim));
    }
    if (attn_scores.size() != static_cast<std::size_t>(n_heads * kNumCells * kNumCells)) {
        attn_scores.resize(static_cast<std::size_t>(n_heads * kNumCells * kNumCells));
        attn_probs.resize(static_cast<std::size_t>(n_heads * kNumCells * kNumCells));
    }
    if (ff_hidden.size() != static_cast<std::size_t>(kNumCells * d_ff)) {
        ff_hidden.resize(static_cast<std::size_t>(kNumCells * d_ff));
    }
}

SudokuDiT SudokuDiT::load(const std::string& sdif_path) {
    return from_archive(load_sdif_file(sdif_path));
}

SudokuDiT SudokuDiT::from_archive(SdifArchive archive) {
    SudokuDiT model;
    model.archive_ = std::move(archive);
    model.bind_weights();
    return model;
}

void SudokuDiT::bind_weights() {
    const auto& cfg = archive_.config;
    const int d = cfg.d_model;
    const int h = cfg.n_heads;
    const int l = cfg.n_layers;
    const int ff = cfg.d_ff;

    std::unordered_set<std::string> expected;
    auto bind_tensor = [&](const std::string& name, std::initializer_list<std::int64_t> shape) {
        expected.insert(name);
        return archive_.require_tensor(name, shape).data();
    };
    auto bind_linear = [&](const std::string& prefix, int out_f, int in_f) -> LinearWeights {
        LinearWeights lw;
        lw.weight = bind_tensor(prefix + ".weight", {out_f, in_f});
        lw.bias = bind_tensor(prefix + ".bias", {out_f});
        lw.weight_t = transpose_2d(lw.weight, out_f, in_f);
        return lw;
    };

    if (cfg.model_type == ModelType::Masked) {
        tok_emb_ = bind_tensor("tok_emb.weight", {kNumDigits + 1, d});
    } else {
        in_proj_ = bind_linear("in_proj", d, kContinuousInputDim);
    }

    pos_emb_ = bind_tensor("pos_emb", {1, kNumCells, d});
    time_mlp_0_ = bind_linear("time_mlp.0", d, d);
    time_mlp_2_ = bind_linear("time_mlp.2", d, d);
    rule_mlp_0_ = bind_linear("rule_mlp.0", d, cfg.num_rules);
    rule_mlp_2_ = bind_linear("rule_mlp.2", d, d);

    blocks_.clear();
    blocks_.resize(static_cast<std::size_t>(l));
    for (int i = 0; i < l; ++i) {
        const std::string p = "blocks." + std::to_string(i);
        auto& blk = blocks_[static_cast<std::size_t>(i)];
        blk.edge_bias_weight = bind_tensor(p + ".edge_bias_weight", {h, cfg.num_edge_channels});
        blk.norm1_weight = bind_tensor(p + ".norm1.weight", {d});
        blk.qkv = bind_linear(p + ".qkv", 3 * d, d);
        blk.proj = bind_linear(p + ".proj", d, d);
        blk.norm2_weight = bind_tensor(p + ".norm2.weight", {d});
        blk.fc1 = bind_linear(p + ".fc1", ff, d);
        blk.fc2 = bind_linear(p + ".fc2", d, ff);
        blk.adaLN = bind_linear(p + ".adaLN", 6 * d, d);
    }

    final_norm_weight_ = bind_tensor("final_norm.weight", {d});
    final_adaLN_ = bind_linear("final_adaLN", 2 * d, d);
    head_ = bind_linear("head", kNumDigits, d);

    if (archive_.tensors.size() != expected.size()) {
        for (const auto& [name, _] : archive_.tensors) {
            if (expected.find(name) == expected.end()) {
                throw std::runtime_error("Unexpected tensor in SDIF archive: " + name);
            }
        }
    }
}

void SudokuDiT::forward_masked(
    const int* tokens,
    float t,
    const std::array<std::uint8_t, kNumRules>& rule_mask,
    float* logits_out,
    ForwardWorkspace& ws,
    GemmMode gemm_mode
) const {
    if (archive_.config.model_type != ModelType::Masked) {
        throw std::logic_error("forward_masked called on a continuous SudokuDiT model.");
    }
    const auto& cfg = archive_.config;
    const int d = cfg.d_model;
    ws.ensure(d, cfg.n_heads, cfg.d_ff);

    for (int cell = 0; cell < kNumCells; ++cell) {
        const int tok = tokens[cell];
        if (tok < 0 || tok > kNumDigits) {
            throw std::invalid_argument("Masked token out of range 0..9.");
        }
        const float* emb = tok_emb_ + static_cast<std::size_t>(tok) * d;
        const float* pos = pos_emb_ + static_cast<std::size_t>(cell) * d;
        float* dst = ws.h.data() + static_cast<std::size_t>(cell) * d;
        for (int j = 0; j < d; ++j) {
            dst[j] = emb[j] + pos[j];
        }
    }

    run_backbone(t, rule_mask, logits_out, ws, gemm_mode);
}

void SudokuDiT::forward_continuous(
    const float* x_in,
    float t,
    const std::array<std::uint8_t, kNumRules>& rule_mask,
    float* logits_out,
    ForwardWorkspace& ws,
    GemmMode gemm_mode
) const {
    if (archive_.config.model_type != ModelType::Continuous) {
        throw std::logic_error("forward_continuous called on a masked SudokuDiT model.");
    }
    const auto& cfg = archive_.config;
    const int d = cfg.d_model;
    ws.ensure(d, cfg.n_heads, cfg.d_ff);

    linear_with_wt(
        x_in, in_proj_.weight, in_proj_.weight_t.data(), in_proj_.bias,
        ws.h.data(), kNumCells, d, kContinuousInputDim, gemm_mode
    );
    const int total = kNumCells * d;
    for (int i = 0; i < total; ++i) {
        ws.h[static_cast<std::size_t>(i)] += pos_emb_[i];
    }

    run_backbone(t, rule_mask, logits_out, ws, gemm_mode);
}

void SudokuDiT::run_backbone(
    float t,
    const std::array<std::uint8_t, kNumRules>& rule_mask,
    float* logits_out,
    ForwardWorkspace& ws,
    GemmMode gemm_mode
) const {
    const auto& cfg = archive_.config;
    const int d = cfg.d_model;
    const int n_heads = cfg.n_heads;
    const int head_dim = d / n_heads;
    const int d_ff = cfg.d_ff;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Conditioning vector: cond = time_mlp(sinusoidal_time_embed(t)) + rule_mlp(rule_mask)
    sinusoidal_time_embed(t, ws.t_emb.data(), d);
    linear_with_wt(
        ws.t_emb.data(), time_mlp_0_.weight, time_mlp_0_.weight_t.data(), time_mlp_0_.bias,
        ws.t_mlp_h.data(), 1, d, d, gemm_mode
    );
    silu_inplace(ws.t_mlp_h.data(), d);
    linear_with_wt(
        ws.t_mlp_h.data(), time_mlp_2_.weight, time_mlp_2_.weight_t.data(), time_mlp_2_.bias,
        ws.t_mlp_out.data(), 1, d, d, gemm_mode
    );

    float rule_vec[kNumRules];
    for (int i = 0; i < kNumRules; ++i) {
        rule_vec[i] = static_cast<float>(rule_mask[static_cast<std::size_t>(i)]);
    }
    linear_with_wt(
        rule_vec, rule_mlp_0_.weight, rule_mlp_0_.weight_t.data(), rule_mlp_0_.bias,
        ws.r_mlp_h.data(), 1, d, kNumRules, gemm_mode
    );
    silu_inplace(ws.r_mlp_h.data(), d);
    linear_with_wt(
        ws.r_mlp_h.data(), rule_mlp_2_.weight, rule_mlp_2_.weight_t.data(), rule_mlp_2_.bias,
        ws.r_mlp_out.data(), 1, d, d, gemm_mode
    );

    for (int i = 0; i < d; ++i) {
        ws.cond_silu[static_cast<std::size_t>(i)] =
            ws.t_mlp_out[static_cast<std::size_t>(i)] + ws.r_mlp_out[static_cast<std::size_t>(i)];
    }
    silu_inplace(ws.cond_silu.data(), d);

    // Read static precomputed 9x81x81 base edge masks directly (zero 236KB copy per step).
    const auto& base_edges = base_edge_masks();
    int active_channels[kNumEdgeChannels];
    int num_active_channels = 0;
    for (int k = 0; k < kNumEdgeChannels; ++k) {
        if (rule_mask[static_cast<std::size_t>(kChannelToRuleBit[static_cast<std::size_t>(k)])] != 0) {
            active_channels[num_active_channels++] = k;
        }
    }

    // Transformer blocks
    for (const auto& blk : blocks_) {
        linear_with_wt(
            ws.cond_silu.data(), blk.adaLN.weight, blk.adaLN.weight_t.data(), blk.adaLN.bias,
            ws.mod6.data(), 1, 6 * d, d, gemm_mode
        );
        const float* shift_msa = ws.mod6.data() + 0 * d;
        const float* scale_msa = ws.mod6.data() + 1 * d;
        const float* gate_msa  = ws.mod6.data() + 2 * d;
        const float* shift_mlp = ws.mod6.data() + 3 * d;
        const float* scale_mlp = ws.mod6.data() + 4 * d;
        const float* gate_mlp  = ws.mod6.data() + 5 * d;

        // Multi-head edge-biased self-attention
        rmsnorm(ws.h.data(), blk.norm1_weight, ws.h_norm.data(), kNumCells, d);
        modulate(ws.h_norm.data(), shift_msa, scale_msa, ws.h_mod.data(), kNumCells, d);
        linear_with_wt(
            ws.h_mod.data(), blk.qkv.weight, blk.qkv.weight_t.data(), blk.qkv.bias,
            ws.qkv.data(), kNumCells, 3 * d, d, gemm_mode
        );

        constexpr int kPairs = kNumCells * kNumCells;
        const int n_threads = get_num_threads();
        const bool par_heads = (gemm_mode == GemmMode::Optimized) && has_openmp() &&
                               (n_threads > 1) && (n_heads >= 4) && (d >= 128);
        const std::size_t head_elems = static_cast<std::size_t>(kNumCells) * head_dim;

#if SDIF_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(std::min(n_threads, n_heads)) if (par_heads)
#endif
        for (int hd = 0; hd < n_heads; ++hd) {
            const int h_off = hd * head_dim;
            float* qh = ws.q_head.data() + static_cast<std::size_t>(hd) * head_elems;
            float* kh = ws.k_head.data() + static_cast<std::size_t>(hd) * head_elems;
            float* kht = ws.k_head_t.data() + static_cast<std::size_t>(hd) * head_elems;
            float* vh = ws.v_head.data() + static_cast<std::size_t>(hd) * head_elems;
            float* scores = ws.attn_scores.data() + static_cast<std::size_t>(hd) * kPairs;
            float* probs = ws.attn_probs.data() + static_cast<std::size_t>(hd) * kPairs;
            float* ctx = ws.ctx_head.data() + static_cast<std::size_t>(hd) * head_elems;

            for (int cell = 0; cell < kNumCells; ++cell) {
                const float* row = ws.qkv.data() + static_cast<std::size_t>(cell) * (3 * d);
                float* q_dst = qh + static_cast<std::size_t>(cell) * head_dim;
                float* k_dst = kh + static_cast<std::size_t>(cell) * head_dim;
                float* v_dst = vh + static_cast<std::size_t>(cell) * head_dim;
                for (int j = 0; j < head_dim; ++j) {
                    q_dst[j] = row[0 * d + h_off + j];
                    k_dst[j] = row[1 * d + h_off + j];
                    v_dst[j] = row[2 * d + h_off + j];
                }
            }

            if (gemm_mode == GemmMode::Naive) {
                linear_naive(qh, kh, nullptr, scores, kNumCells, kNumCells, head_dim);
            } else {
                for (int cell = 0; cell < kNumCells; ++cell) {
                    const float* kr = kh + static_cast<std::size_t>(cell) * head_dim;
                    for (int j = 0; j < head_dim; ++j) {
                        kht[static_cast<std::size_t>(j) * kNumCells + cell] = kr[j];
                    }
                }
                linear_wt_blocked_omp(qh, kht, nullptr, scores, kNumCells, kNumCells, head_dim);
            }

            // Scale scores and add learned per-head edge bias via contiguous SAXPY loops.
            for (int p = 0; p < kPairs; ++p) {
                scores[p] *= attn_scale;
            }
            const float* eb_w = blk.edge_bias_weight + static_cast<std::size_t>(hd) * kNumEdgeChannels;
            for (int ac = 0; ac < num_active_channels; ++ac) {
                const int ch = active_channels[ac];
                const float w = eb_w[ch];
                if (w == 0.0f) continue;
                const float* __restrict mask = base_edges.data() + static_cast<std::size_t>(ch) * kPairs;
                for (int p = 0; p < kPairs; ++p) {
                    scores[p] += w * mask[p];
                }
            }

            softmax_rows(scores, probs, kNumCells, kNumCells);

            // ctx[81, head_dim] = probs[81, 81] @ vh[81, head_dim]
            if (gemm_mode == GemmMode::Naive) {
                matmul_naive(probs, vh, ctx, kNumCells, head_dim, kNumCells);
            } else {
                matmul_blocked_omp(probs, vh, ctx, kNumCells, head_dim, kNumCells);
            }

            // Scatter head context into attn_cat[81, d_model] (disjoint column slices per head).
            for (int cell = 0; cell < kNumCells; ++cell) {
                const float* src = ctx + static_cast<std::size_t>(cell) * head_dim;
                float* dst = ws.attn_cat.data() + static_cast<std::size_t>(cell) * d + h_off;
                for (int j = 0; j < head_dim; ++j) {
                    dst[j] = src[j];
                }
            }
        }

        linear_with_wt(
            ws.attn_cat.data(), blk.proj.weight, blk.proj.weight_t.data(), blk.proj.bias,
            ws.attn_out.data(), kNumCells, d, d, gemm_mode
        );
        add_gated_residual(ws.h.data(), ws.attn_out.data(), gate_msa, kNumCells, d);

        // Feed-forward network
        rmsnorm(ws.h.data(), blk.norm2_weight, ws.h_norm.data(), kNumCells, d);
        modulate(ws.h_norm.data(), shift_mlp, scale_mlp, ws.h_mod.data(), kNumCells, d);
        linear_with_wt(
            ws.h_mod.data(), blk.fc1.weight, blk.fc1.weight_t.data(), blk.fc1.bias,
            ws.ff_hidden.data(), kNumCells, d_ff, d, gemm_mode
        );
        gelu_tanh_inplace(ws.ff_hidden.data(), kNumCells * d_ff);
        linear_with_wt(
            ws.ff_hidden.data(), blk.fc2.weight, blk.fc2.weight_t.data(), blk.fc2.bias,
            ws.ff_out.data(), kNumCells, d, d_ff, gemm_mode
        );
        add_gated_residual(ws.h.data(), ws.ff_out.data(), gate_mlp, kNumCells, d);
    }

    // Final adaLN + norm + head -> [81, 9]
    linear_with_wt(
        ws.cond_silu.data(), final_adaLN_.weight, final_adaLN_.weight_t.data(), final_adaLN_.bias,
        ws.mod2.data(), 1, 2 * d, d, gemm_mode
    );
    const float* shift_final = ws.mod2.data() + 0 * d;
    const float* scale_final = ws.mod2.data() + 1 * d;
    rmsnorm(ws.h.data(), final_norm_weight_, ws.h_norm.data(), kNumCells, d);
    modulate(ws.h_norm.data(), shift_final, scale_final, ws.h_mod.data(), kNumCells, d);
    linear_with_wt(
        ws.h_mod.data(), head_.weight, head_.weight_t.data(), head_.bias,
        logits_out, kNumCells, kNumDigits, d, gemm_mode
    );
}

std::array<float, kNumCells * kNumDigits> SudokuDiT::forward_masked(
    const std::array<int, kNumCells>& tokens,
    float t,
    const std::array<std::uint8_t, kNumRules>& rule_mask,
    GemmMode gemm_mode
) const {
    ForwardWorkspace ws;
    std::array<float, kNumCells * kNumDigits> out{};
    forward_masked(tokens.data(), t, rule_mask, out.data(), ws, gemm_mode);
    return out;
}

std::array<float, kNumCells * kNumDigits> SudokuDiT::forward_continuous(
    const float* x_in,
    float t,
    const std::array<std::uint8_t, kNumRules>& rule_mask,
    GemmMode gemm_mode
) const {
    ForwardWorkspace ws;
    std::array<float, kNumCells * kNumDigits> out{};
    forward_continuous(x_in, t, rule_mask, out.data(), ws, gemm_mode);
    return out;
}

}  // namespace sdif
