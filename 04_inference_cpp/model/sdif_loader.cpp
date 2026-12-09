#include "model/sdif_loader.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sdif {

namespace {

struct RawSdifHeader {
    char magic[4];
    std::uint32_t version;
    std::uint32_t model_type;
    std::uint32_t d_model;
    std::uint32_t n_heads;
    std::uint32_t n_layers;
    std::uint32_t d_ff;
    std::uint32_t num_rules;
    std::uint32_t num_edge_channels;
    std::uint32_t dtype;
    std::uint32_t num_tensors;
    std::uint32_t reserved[5];
};
static_assert(sizeof(RawSdifHeader) == kSdifHeaderSize, "RawSdifHeader must be 64 bytes");

struct RawSdifEntry {
    char name[64];
    std::uint32_t ndim;
    std::uint32_t shape[4];
    std::uint32_t dtype;
    std::uint64_t offset;
    std::uint64_t nbytes;
    std::uint32_t reserved[6];
};
static_assert(sizeof(RawSdifEntry) == kSdifEntrySize, "RawSdifEntry must be 128 bytes");

}  // namespace

const Tensor& SdifArchive::require_tensor(
    const std::string& name,
    std::initializer_list<std::int64_t> expected_shape
) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) {
        throw std::runtime_error("Missing required .sdif tensor: " + name);
    }
    if (!it->second.has_shape(expected_shape)) {
        std::string exp = "[";
        bool first = true;
        for (std::int64_t d : expected_shape) {
            if (!first) exp += ", ";
            first = false;
            exp += std::to_string(d);
        }
        exp += "]";
        throw std::runtime_error(
            "Shape mismatch for tensor '" + name + "': got " + it->second.shape_string() +
            ", expected " + exp
        );
    }
    return it->second;
}

SdifArchive load_sdif_from_bytes(
    const std::uint8_t* data,
    std::size_t size,
    const std::string& source_label
) {
    if (!data || size < kSdifHeaderSize) {
        throw std::runtime_error(
            "SDIF file '" + source_label + "' is truncated (" + std::to_string(size) +
            " bytes < 64-byte header)."
        );
    }

    RawSdifHeader hdr{};
    std::memcpy(&hdr, data, kSdifHeaderSize);

    if (std::memcmp(hdr.magic, "SDIF", 4) != 0) {
        throw std::runtime_error("Invalid SDIF magic in '" + source_label + "'.");
    }
    if (hdr.version != kSdifVersion) {
        throw std::runtime_error(
            "Unsupported SDIF version " + std::to_string(hdr.version) + " in '" + source_label + "'."
        );
    }
    if (hdr.model_type > 1) {
        throw std::runtime_error(
            "Unknown SDIF model_type " + std::to_string(hdr.model_type) + " in '" + source_label + "'."
        );
    }
    if (hdr.d_model == 0 || (hdr.d_model % 2) != 0) {
        throw std::runtime_error("Invalid SDIF d_model: must be positive even.");
    }
    if (hdr.n_heads == 0 || (hdr.d_model % hdr.n_heads) != 0) {
        throw std::runtime_error("Invalid SDIF n_heads: must divide d_model.");
    }
    if (hdr.n_layers == 0 || hdr.d_ff == 0) {
        throw std::runtime_error("Invalid SDIF n_layers or d_ff.");
    }
    if (hdr.num_rules != 5 || hdr.num_edge_channels != 9) {
        throw std::runtime_error("Unsupported SDIF num_rules or num_edge_channels.");
    }
    if (hdr.dtype != kSdifDtypeFloat32) {
        throw std::runtime_error(
            "Unsupported SDIF dtype " + std::to_string(hdr.dtype) + " (expected float32=0)."
        );
    }
    if (hdr.num_tensors == 0 || hdr.num_tensors > 100000) {
        throw std::runtime_error("Invalid SDIF num_tensors: " + std::to_string(hdr.num_tensors));
    }

    const std::uint64_t dir_bytes =
        static_cast<std::uint64_t>(hdr.num_tensors) * static_cast<std::uint64_t>(kSdifEntrySize);
    const std::uint64_t dir_end = static_cast<std::uint64_t>(kSdifHeaderSize) + dir_bytes;
    const std::uint64_t data_start = align_up_size(static_cast<std::size_t>(dir_end), kSdifAlignment);
    if (data_start > size) {
        throw std::runtime_error(
            "SDIF file '" + source_label + "' is truncated before tensor directory end."
        );
    }

    SdifArchive archive;
    archive.config.model_type = static_cast<ModelType>(hdr.model_type);
    archive.config.d_model = static_cast<int>(hdr.d_model);
    archive.config.n_heads = static_cast<int>(hdr.n_heads);
    archive.config.n_layers = static_cast<int>(hdr.n_layers);
    archive.config.d_ff = static_cast<int>(hdr.d_ff);
    archive.config.num_rules = static_cast<int>(hdr.num_rules);
    archive.config.num_edge_channels = static_cast<int>(hdr.num_edge_channels);
    archive.config.dtype = hdr.dtype;
    archive.config.num_tensors = hdr.num_tensors;
    archive.tensors.reserve(hdr.num_tensors);

    for (std::uint32_t idx = 0; idx < hdr.num_tensors; ++idx) {
        RawSdifEntry entry{};
        const std::size_t entry_off =
            kSdifHeaderSize + static_cast<std::size_t>(idx) * kSdifEntrySize;
        std::memcpy(&entry, data + entry_off, kSdifEntrySize);

        const void* nul_ptr = std::memchr(entry.name, '\0', sizeof(entry.name));
        if (!nul_ptr) {
            throw std::runtime_error("Non-NUL-terminated tensor name in SDIF directory.");
        }
        const std::size_t name_len = static_cast<const char*>(nul_ptr) - entry.name;
        if (name_len == 0) {
            throw std::runtime_error("Empty tensor name in SDIF directory.");
        }
        std::string name(entry.name, name_len);

        if (archive.tensors.find(name) != archive.tensors.end()) {
            throw std::runtime_error("Duplicate tensor name '" + name + "' in SDIF file.");
        }
        if (entry.ndim < 1 || entry.ndim > 4) {
            throw std::runtime_error("Invalid ndim for tensor '" + name + "'.");
        }
        if (entry.dtype != kSdifDtypeFloat32) {
            throw std::runtime_error("Unsupported dtype for tensor '" + name + "'.");
        }
        if (entry.offset < data_start || (entry.offset % kSdifAlignment) != 0) {
            throw std::runtime_error(
                "Invalid or unaligned offset for tensor '" + name + "'."
            );
        }

        std::uint64_t numel = 1;
        Tensor tensor;
        tensor.ndim = static_cast<int>(entry.ndim);
        for (std::uint32_t d = 0; d < entry.ndim; ++d) {
            if (entry.shape[d] == 0) {
                throw std::runtime_error("Zero dimension in tensor '" + name + "'.");
            }
            if (numel > std::numeric_limits<std::uint64_t>::max() / entry.shape[d]) {
                throw std::runtime_error("Shape overflow for tensor '" + name + "'.");
            }
            numel *= entry.shape[d];
            tensor.shape[d] = static_cast<std::int64_t>(entry.shape[d]);
        }

        const std::uint64_t expected_nbytes = numel * sizeof(float);
        if (entry.nbytes != expected_nbytes) {
            throw std::runtime_error(
                "nbytes mismatch for tensor '" + name + "': got " + std::to_string(entry.nbytes) +
                ", expected " + std::to_string(expected_nbytes)
            );
        }
        if (entry.offset > size || entry.nbytes > size - entry.offset) {
            throw std::runtime_error(
                "Tensor '" + name + "' payload range is out of bounds for file size."
            );
        }

        tensor.buffer.resize(static_cast<std::size_t>(numel));
        std::memcpy(
            tensor.data(),
            data + static_cast<std::size_t>(entry.offset),
            static_cast<std::size_t>(entry.nbytes)
        );
        archive.tensors.emplace(std::move(name), std::move(tensor));
    }

    return archive;
}

SdifArchive load_sdif_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open SDIF file: " + path);
    }
    const std::streamsize file_size = ifs.tellg();
    if (file_size < 0) {
        throw std::runtime_error("Failed to determine SDIF file size: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(file_size));
    if (file_size > 0 && !ifs.read(reinterpret_cast<char*>(raw.data()), file_size)) {
        throw std::runtime_error("Failed to read SDIF file: " + path);
    }
    return load_sdif_from_bytes(raw.data(), raw.size(), path);
}

}  // namespace sdif
