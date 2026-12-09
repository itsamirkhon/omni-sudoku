#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace sdif {

inline constexpr std::size_t kCacheLineAlign = 64;

inline std::size_t align_up_size(std::size_t value, std::size_t alignment = kCacheLineAlign) {
    const std::size_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;

    explicit AlignedBuffer(std::size_t count) {
        allocate(count);
    }

    ~AlignedBuffer() {
        release();
    }

    AlignedBuffer(const AlignedBuffer& other) {
        if (other.size_ > 0) {
            allocate(other.size_);
            std::memcpy(data_, other.data_, other.size_ * sizeof(T));
        }
    }

    AlignedBuffer& operator=(const AlignedBuffer& other) {
        if (this == &other) {
            return *this;
        }
        AlignedBuffer tmp(other);
        swap(tmp);
        return *this;
    }

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), capacity_(other.capacity_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    void resize(std::size_t count) {
        if (count <= capacity_) {
            size_ = count;
            return;
        }
        release();
        allocate(count);
    }

    void zero() {
        if (data_ && size_ > 0) {
            std::memset(data_, 0, size_ * sizeof(T));
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    T& operator[](std::size_t idx) noexcept { return data_[idx]; }
    const T& operator[](std::size_t idx) const noexcept { return data_[idx]; }

    void swap(AlignedBuffer& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        std::swap(capacity_, other.capacity_);
    }

private:
    void allocate(std::size_t count) {
        if (count == 0) {
            data_ = nullptr;
            size_ = 0;
            capacity_ = 0;
            return;
        }
        const std::size_t raw_bytes = count * sizeof(T);
        const std::size_t alloc_bytes = align_up_size(raw_bytes, kCacheLineAlign);
        void* ptr = std::aligned_alloc(kCacheLineAlign, alloc_bytes);
        if (!ptr) {
            throw std::bad_alloc();
        }
        data_ = static_cast<T*>(ptr);
        size_ = count;
        capacity_ = alloc_bytes / sizeof(T);
    }

    void release() noexcept {
        if (data_) {
            std::free(data_);
            data_ = nullptr;
            size_ = 0;
            capacity_ = 0;
        }
    }

    T* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

struct Tensor {
    int ndim = 0;
    std::array<std::int64_t, 4> shape{0, 0, 0, 0};
    AlignedBuffer<float> buffer;

    Tensor() = default;

    static Tensor zeros(std::initializer_list<std::int64_t> dims) {
        Tensor t;
        if (dims.size() == 0 || dims.size() > 4) {
            throw std::invalid_argument("Tensor ndim must be 1..4.");
        }
        t.ndim = static_cast<int>(dims.size());
        std::size_t total = 1;
        int i = 0;
        for (std::int64_t d : dims) {
            if (d <= 0) {
                throw std::invalid_argument("Tensor dimensions must be positive.");
            }
            t.shape[i++] = d;
            total *= static_cast<std::size_t>(d);
        }
        t.buffer.resize(total);
        t.buffer.zero();
        return t;
    }

    std::size_t numel() const noexcept { return buffer.size(); }
    float* data() noexcept { return buffer.data(); }
    const float* data() const noexcept { return buffer.data(); }

    bool has_shape(std::initializer_list<std::int64_t> expected) const noexcept {
        if (ndim != static_cast<int>(expected.size())) {
            return false;
        }
        int i = 0;
        for (std::int64_t d : expected) {
            if (shape[i++] != d) {
                return false;
            }
        }
        return true;
    }

    std::string shape_string() const {
        std::string s = "[";
        for (int i = 0; i < ndim; ++i) {
            if (i > 0) s += ", ";
            s += std::to_string(shape[i]);
        }
        s += "]";
        return s;
    }
};

}  // namespace sdif
