#include "core/json.hpp"
#include "core/ops.hpp"
#include "core/tensor.hpp"
#include "diffusion/rules.hpp"
#include "diffusion/samplers.hpp"
#include "model/sdif_loader.hpp"
#include "model/sudoku_dit.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace sdif;
namespace fs = std::filesystem;

int g_tests_run = 0;
int g_tests_passed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("CHECK failed at line ") + std::to_string(__LINE__) + \
                                     ": " #cond);                                                  \
        }                                                                                          \
    } while (0)

template <typename Fn>
void run_test(const std::string& name, Fn&& fn) {
    ++g_tests_run;
    try {
        fn();
        ++g_tests_passed;
        std::cout << "[PASS] " << name << '\n';
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << name << ": " << ex.what() << '\n';
    }
}

void test_gemm_naive_vs_blocked() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const std::vector<std::array<int, 3>> shapes = {
        {81, 64, 64},
        {81, 67, 53},
        {1, 128, 64},
        {81, 192, 64},
        {17, 29, 31},
    };

    for (const auto& shp : shapes) {
        const int M = shp[0], N = shp[1], K = shp[2];
        AlignedBuffer<float> A(static_cast<std::size_t>(M * K));
        AlignedBuffer<float> B_nn(static_cast<std::size_t>(K * N));
        AlignedBuffer<float> W_nt(static_cast<std::size_t>(N * K));
        AlignedBuffer<float> bias(static_cast<std::size_t>(N));
        AlignedBuffer<float> C_naive(static_cast<std::size_t>(M * N));
        AlignedBuffer<float> C_opt(static_cast<std::size_t>(M * N));

        for (std::size_t i = 0; i < A.size(); ++i) A[i] = dist(rng);
        for (std::size_t i = 0; i < B_nn.size(); ++i) B_nn[i] = dist(rng);
        for (std::size_t i = 0; i < W_nt.size(); ++i) W_nt[i] = dist(rng);
        for (std::size_t i = 0; i < bias.size(); ++i) bias[i] = dist(rng);

        matmul_naive(A.data(), B_nn.data(), C_naive.data(), M, N, K);
        matmul_blocked_omp(A.data(), B_nn.data(), C_opt.data(), M, N, K);
        float max_diff_nn = 0.0f;
        for (std::size_t i = 0; i < C_naive.size(); ++i) {
            max_diff_nn = std::max(max_diff_nn, std::fabs(C_naive[i] - C_opt[i]));
        }
        CHECK(max_diff_nn < 1e-5f);

        linear_naive(A.data(), W_nt.data(), bias.data(), C_naive.data(), M, N, K);
        linear_blocked_omp(A.data(), W_nt.data(), bias.data(), C_opt.data(), M, N, K);
        float max_diff_nt = 0.0f;
        for (std::size_t i = 0; i < C_naive.size(); ++i) {
            max_diff_nt = std::max(max_diff_nt, std::fabs(C_naive[i] - C_opt[i]));
        }
        CHECK(max_diff_nt < 1e-5f);
    }
}

void test_core_ops() {
    // RMSNorm
    const float x[4] = {1.0f, -2.0f, 3.0f, -4.0f};
    const float w[4] = {1.0f, 2.0f, 0.5f, 1.5f};
    float out[4] = {};
    rmsnorm(x, w, out, 1, 4, 1e-6f);
    const float inv_rms = 1.0f / std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::fabs(out[i] - x[i] * inv_rms * w[i]) < 1e-6f);
    }

    // GELU tanh
    const float gx[3] = {-1.0f, 0.0f, 1.0f};
    float gout[3] = {};
    gelu_tanh(gx, gout, 3);
    CHECK(std::fabs(gout[1]) < 1e-7f);
    CHECK(std::fabs(gout[2] - 0.841192f) < 1e-4f);
    CHECK(std::fabs(gout[0] - (-0.158808f)) < 1e-4f);

    // Softmax with -inf masking
    const float sx[4] = {1.0f, -std::numeric_limits<float>::infinity(), 2.0f, 1.0f};
    float sout[4] = {};
    softmax_rows(sx, sout, 1, 4);
    CHECK(sout[1] == 0.0f);
    const float sum = sout[0] + sout[1] + sout[2] + sout[3];
    CHECK(std::fabs(sum - 1.0f) < 1e-6f);
    CHECK(sout[2] > sout[0]);

    // Sinusoidal time embedding
    float temb[8] = {};
    sinusoidal_time_embed(0.0f, temb, 8);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::fabs(temb[i] - 1.0f) < 1e-6f);      // cos(0) == 1
        CHECK(std::fabs(temb[4 + i] - 0.0f) < 1e-6f);  // sin(0) == 0
    }
}

void test_json_roundtrip() {
    const std::string raw = R"({"id":"p1","arr":[1,-2.5,3e-4,true,false,null],"nested":{"k":"a\"b\\c"}})";
    const Json parsed = Json::parse(raw);
    CHECK(parsed.at("id").as_string() == "p1");
    CHECK(parsed.at("arr").as_array().size() == 6);
    CHECK(std::fabs(parsed.at("arr").as_array()[2].as_double() - 3e-4) < 1e-12);
    CHECK(parsed.at("arr").as_array()[3].as_bool() == true);
    CHECK(parsed.at("arr").as_array()[5].is_null());
    CHECK(parsed.at("nested").at("k").as_string() == "a\"b\\c");
    const Json reparsed = Json::parse(parsed.dump());
    CHECK(reparsed.at("nested").at("k").as_string() == "a\"b\\c");
}

void test_sdif_corruption_checks() {
    // 1. Truncated buffer
    std::vector<std::uint8_t> tiny(16, 0);
    bool threw = false;
    try {
        (void)load_sdif_from_bytes(tiny.data(), tiny.size(), "tiny");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // 2. Bad magic
    std::vector<std::uint8_t> bad_magic(256, 0);
    std::memcpy(bad_magic.data(), "BAD!", 4);
    threw = false;
    try {
        (void)load_sdif_from_bytes(bad_magic.data(), bad_magic.size(), "bad_magic");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // 3. Bad version
    std::vector<std::uint8_t> bad_ver(256, 0);
    std::memcpy(bad_ver.data(), "SDIF", 4);
    std::uint32_t ver = 99;
    std::memcpy(bad_ver.data() + 4, &ver, 4);
    threw = false;
    try {
        (void)load_sdif_from_bytes(bad_ver.data(), bad_ver.size(), "bad_ver");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // 4. Unaligned offset in tensor directory
    std::vector<std::uint8_t> bad_off(512, 0);
    std::memcpy(bad_off.data(), "SDIF", 4);
    const std::uint32_t hdr_fields[10] = {1, 0, 64, 4, 2, 128, 5, 9, 0, 1};
    std::memcpy(bad_off.data() + 4, hdr_fields, sizeof(hdr_fields));
    std::memcpy(bad_off.data() + 64, "tok_emb.weight", 14);
    const std::uint32_t ndim = 1;
    const std::uint32_t dim0 = 4;
    const std::uint64_t unaligned_offset = 196;  // Not multiple of 64
    const std::uint64_t nbytes = 16;
    std::memcpy(bad_off.data() + 64 + 64, &ndim, 4);
    std::memcpy(bad_off.data() + 64 + 68, &dim0, 4);
    std::memcpy(bad_off.data() + 64 + 88, &unaligned_offset, 8);
    std::memcpy(bad_off.data() + 64 + 96, &nbytes, 8);
    threw = false;
    try {
        (void)load_sdif_from_bytes(bad_off.data(), bad_off.size(), "bad_off");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

void test_edge_graph() {
    std::vector<float> all_edges(9 * 81 * 81, 0.0f);
    build_edge_tensor(RuleMask{1, 1, 1, 1, 1}, all_edges.data());

    auto count_channel = [&](int ch) {
        int cnt = 0;
        for (int i = 0; i < 81 * 81; ++i) {
            if (all_edges[static_cast<std::size_t>(ch) * 81 * 81 + i] > 0.5f) ++cnt;
        }
        return cnt;
    };

    CHECK(count_channel(0) == 81);   // self
    CHECK(count_channel(1) == 648);  // same_row: 81 * 8
    CHECK(count_channel(2) == 648);  // same_col: 81 * 8
    CHECK(count_channel(3) == 648);  // same_box: 81 * 8
    CHECK(count_channel(4) == 72);   // main_diag: 9 * 8
    CHECK(count_channel(5) == 72);   // anti_diag: 9 * 8
    CHECK(count_channel(6) == 288);  // hyper_window: 4 * 9 * 8
    CHECK(count_channel(7) == 544);  // anti_king: 4*3 + 28*5 + 49*8
    CHECK(count_channel(8) == 448);  // anti_knight: 8*(8*7)? wait: 2*(7*8*4)=448!

    // Check symmetry on every channel
    for (int ch = 0; ch < 9; ++ch) {
        for (int i = 0; i < 81; ++i) {
            for (int j = 0; j < 81; ++j) {
                const float a = all_edges[static_cast<std::size_t>(ch) * 81 * 81 + i * 81 + j];
                const float b = all_edges[static_cast<std::size_t>(ch) * 81 * 81 + j * 81 + i];
                CHECK(a == b);
            }
        }
    }

    // Check gating for classic-only zeros channels 4..8
    std::vector<float> classic_edges(9 * 81 * 81, 0.0f);
    build_edge_tensor(RuleMask{1, 0, 0, 0, 0}, classic_edges.data());
    for (int ch = 4; ch < 9; ++ch) {
        for (int i = 0; i < 81 * 81; ++i) {
            CHECK(classic_edges[static_cast<std::size_t>(ch) * 81 * 81 + i] == 0.0f);
        }
    }
}

void test_exact_solver_all_rules() {
    struct Case {
        const char* rule_key;
        const char* puzzle;
        const char* solution;
    };
    const std::vector<Case> cases = {
        {
            "classic",
            "075009000010402078000000060240351000700000400000000000002005600060720014087004003",
            "675819342319462578824573169248351796731986425956247831492135687563728914187694253",
        },
        {
            "classic+diagonal",
            "001000050000005030005000000000031000000078065000002000800000000400003009000900020",
            "381769254294185736765324891578631942932478165146592387859216473427853619613947528",
        },
        {
            "classic+anti_king",
            "000002301000090462020603090001000826000000050087000000000304600408001000000000200",
            "869452371153798462724613598531947826942836157687125943215374689498261735376589214",
        },
        {
            "classic+anti_knight",
            "000100209000000400030070080009200000080000020005780000020004008090007000050000340",
            "748163259961852473532479681379241865486935127215786934623514798894327516157698342",
        },
        {
            "classic+hyper",
            "000000000750000014028000506000004000070009000004001000600000050003010070000005061",
            "436152789759386214128497536361724895275869143984531627617243958593618472842975361",
        },
        {
            "classic+diagonal+anti_king",
            "098000006365041000070000001000002000600050007080069012000003809900800720000500000",
            "198327456365941278274685931519732684642158397783469512451273869936814725827596143",
        },
    };

    for (const auto& c : cases) {
        const RuleMask rm = parse_rule_key(c.rule_key);
        const Grid puzzle = parse_grid_string(c.puzzle);
        const ExactSolveResult res = solve_exact(puzzle, rm, 2);
        CHECK(res.valid_clues);
        CHECK(res.solutions_count == 1);
        CHECK(grid_to_string(res.first_solution) == c.solution);
        CHECK(is_valid_solution(res.first_solution, rm, &puzzle));
    }

    // Invalid clue conflict check (duplicate 5 in row 1)
    Grid bad_puzzle = parse_grid_string(cases[0].puzzle);
    bad_puzzle[0] = 5;
    const ExactSolveResult bad_res = solve_exact(bad_puzzle, RuleMask{1, 0, 0, 0, 0}, 2);
    CHECK(!bad_res.valid_clues);
    CHECK(bad_res.solutions_count == 0);
}

void verify_parity_pair(const fs::path& sdif_path, const fs::path& fixture_path) {
    CHECK(fs::exists(sdif_path));
    CHECK(fs::exists(fixture_path));

    const SudokuDiT model = SudokuDiT::load(sdif_path.string());
    std::ifstream ifs(fixture_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const Json fx = Json::parse(oss.str());

    RuleMask rule_mask{};
    for (std::size_t i = 0; i < 5; ++i) {
        rule_mask[i] = static_cast<std::uint8_t>(fx.at("rule_mask").as_array()[i].as_int() != 0 ? 1 : 0);
    }
    const float t = static_cast<float>(fx.at("t").as_double());
    const auto& ref_logits = fx.at("logits").as_array();

    for (GemmMode mode : {GemmMode::Optimized, GemmMode::Naive}) {
        std::array<float, kNumCells * kNumDigits> logits{};
        if (model.model_type() == ModelType::Masked) {
            Grid tokens{};
            const auto& x_arr = fx.at("x_input").as_array();
            for (std::size_t i = 0; i < 81; ++i) tokens[i] = x_arr[i].as_int();
            logits = model.forward_masked(tokens, t, rule_mask, mode);
        } else {
            std::array<float, kNumCells * kContinuousInputDim> x_in{};
            const auto& x_arr = fx.at("x_input").as_array();
            for (std::size_t i = 0; i < 81; ++i) {
                const auto& row = x_arr[i].as_array();
                for (std::size_t j = 0; j < kContinuousInputDim; ++j) {
                    x_in[i * kContinuousInputDim + j] = static_cast<float>(row[j].as_double());
                }
            }
            logits = model.forward_continuous(x_in.data(), t, rule_mask, mode);
        }

        double max_diff = 0.0;
        for (std::size_t i = 0; i < 81; ++i) {
            const auto& row = ref_logits[i].as_array();
            for (std::size_t d = 0; d < 9; ++d) {
                max_diff = std::max(
                    max_diff,
                    std::fabs(static_cast<double>(logits[i * 9 + d]) - row[d].as_double())
                );
            }
        }
        std::cout << "  parity (" << model_type_name(model.model_type()) << ", "
                  << (mode == GemmMode::Optimized ? "optimized" : "naive")
                  << ") max_abs_diff=" << max_diff << '\n';
        CHECK(max_diff < 1e-4);
    }
}

void test_smoke_parity_and_samplers() {
    const fs::path root(SDIF_PROJECT_ROOT);
    const fs::path masked_sdif = root / "02_training/artifacts/smoke_masked/best.sdif";
    const fs::path masked_fx = root / "02_training/artifacts/smoke_masked/parity_fixture.json";
    const fs::path cont_sdif = root / "02_training/artifacts/smoke_continuous/best.sdif";
    const fs::path cont_fx = root / "02_training/artifacts/smoke_continuous/parity_fixture.json";

    verify_parity_pair(masked_sdif, masked_fx);
    verify_parity_pair(cont_sdif, cont_fx);

    const Grid puzzle = parse_grid_string(
        "075009000010402078000000060240351000700000400000000000002005600060720014087004003"
    );
    const RuleMask rm{1, 0, 0, 0, 0};

    // Test MaskedDiffusionSampler clue preservation & trajectory across all 4 strategies
    const SudokuDiT masked_model = SudokuDiT::load(masked_sdif.string());
    for (UnmaskStrategy strat : {UnmaskStrategy::Margin, UnmaskStrategy::Confidence,
                                 UnmaskStrategy::Entropy, UnmaskStrategy::Random}) {
        MaskedSampleOptions opts;
        opts.steps = 8;
        opts.strategy = strat;
        opts.constraint_guidance = (strat == UnmaskStrategy::Margin);
        opts.seed = 42;
        opts.record_trajectory = true;
        const SampleResult r = MaskedDiffusionSampler::sample(masked_model, puzzle, rm, opts);
        CHECK(check_clues_preserved(puzzle, r.solution));
        CHECK(r.trajectory.size() == 8);
        for (int i = 0; i < 81; ++i) {
            CHECK(r.solution[static_cast<std::size_t>(i)] >= 1 &&
                  r.solution[static_cast<std::size_t>(i)] <= 9);
            float psum = 0.0f;
            for (int d = 0; d < 9; ++d) psum += r.trajectory.back().probs[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)];
            CHECK(std::fabs(psum - 1.0f) < 1e-4f);
        }
    }

    // Test ContinuousDDIMSampler clue preservation & determinism
    const SudokuDiT cont_model = SudokuDiT::load(cont_sdif.string());
    ContinuousSampleOptions copts;
    copts.steps = 8;
    copts.eta = 0.0f;
    copts.seed = 99;
    copts.record_trajectory = true;
    const SampleResult cr1 = ContinuousDDIMSampler::sample(cont_model, puzzle, rm, copts);
    const SampleResult cr2 = ContinuousDDIMSampler::sample(cont_model, puzzle, rm, copts);
    CHECK(check_clues_preserved(puzzle, cr1.solution));
    CHECK(grid_to_string(cr1.solution) == grid_to_string(cr2.solution));
    CHECK(cr1.trajectory.size() == 8);
    for (int i = 0; i < 81; ++i) {
        CHECK(cr1.solution[static_cast<std::size_t>(i)] >= 1 &&
              cr1.solution[static_cast<std::size_t>(i)] <= 9);
    }
}

}  // namespace

int main() {
    run_test("gemm_naive_vs_blocked", test_gemm_naive_vs_blocked);
    run_test("core_ops", test_core_ops);
    run_test("json_roundtrip", test_json_roundtrip);
    run_test("sdif_corruption_checks", test_sdif_corruption_checks);
    run_test("edge_graph_9_channels", test_edge_graph);
    run_test("exact_solver_all_rules_and_ood", test_exact_solver_all_rules);
    run_test("smoke_parity_and_samplers", test_smoke_parity_and_samplers);

    std::cout << "\nSummary: " << g_tests_passed << "/" << g_tests_run << " tests passed.\n";
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
