#pragma once

#include "core/tensor.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace sdif {

inline constexpr std::uint32_t kSdifVersion = 1;
inline constexpr std::uint32_t kSdifHeaderSize = 64;
inline constexpr std::uint32_t kSdifEntrySize = 128;
inline constexpr std::uint32_t kSdifAlignment = 64;
inline constexpr std::uint32_t kSdifDtypeFloat32 = 0;

enum class ModelType : std::uint32_t {
    Masked = 0,
    Continuous = 1,
};

inline const char* model_type_name(ModelType t) noexcept {
    return (t == ModelType::Masked) ? "masked" : "continuous";
}

struct SdifConfig {
    ModelType model_type = ModelType::Masked;
    int d_model = 0;
    int n_heads = 0;
    int n_layers = 0;
    int d_ff = 0;
    int num_rules = 5;
    int num_edge_channels = 9;
    std::uint32_t dtype = kSdifDtypeFloat32;
    std::uint32_t num_tensors = 0;
};

struct SdifArchive {
    SdifConfig config;
    std::unordered_map<std::string, Tensor> tensors;

    const Tensor& require_tensor(
        const std::string& name,
        std::initializer_list<std::int64_t> expected_shape
    ) const;
};

SdifArchive load_sdif_file(const std::string& path);
SdifArchive load_sdif_from_bytes(const std::uint8_t* data, std::size_t size, const std::string& source_label = "<memory>");

}  // namespace sdif
