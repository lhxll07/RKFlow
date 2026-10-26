#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace rk3588::npu {

struct DeviceInfo {
    std::string path;
    uint32_t driver_version;
    uint32_t hardware_version;
    bool iommu;
};

struct Statistics {
    size_t resident_bytes;
    uint32_t tasks_per_submit;
    uint32_t core_mask;
    uint64_t completed_submissions;
    int64_t last_hardware_ns;
    size_t weight_bytes = 0;
    uint64_t buffer_alloc_ns = 0;
    uint64_t weight_pack_ns = 0;
    uint64_t command_build_ns = 0;
    uint64_t last_input_pack_ns = 0;
    uint64_t last_submit_wait_ns = 0;
    uint64_t last_output_merge_ns = 0;
};

class Matmul;

class Device {
public:
    Device();
    const DeviceInfo & info() const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    friend class Matmul;
};

class Matmul {
public:
    enum class Type { fp16, int8 };
    struct PackedWeights;
    using WeightRowReader = std::function<const uint16_t * (size_t)>;
    using Int8WeightRowReader = std::function<const int8_t * (size_t)>;

    static Statistics requirements(size_t rows, size_t columns, size_t inner, Type type = Type::fp16);
    Matmul(const Device & device, size_t rows, size_t columns, size_t inner,
           const uint16_t * weights_nk, uint32_t core_mask = 7);
    Matmul(const Device & device, size_t rows, size_t columns, size_t inner,
           const WeightRowReader & read_row, uint32_t core_mask = 7);
    Matmul(const Device & device, size_t rows, size_t columns, size_t inner,
           const int8_t * weights_nk, uint32_t core_mask = 7);
    Matmul(const Device & device, size_t rows, size_t columns, size_t inner,
           const Int8WeightRowReader & read_row, uint32_t core_mask = 7);
    Matmul(const std::shared_ptr<const PackedWeights> & weights, size_t rows, uint32_t core_mask = 7);
    ~Matmul();
    Matmul(const Matmul &) = delete;
    Matmul & operator=(const Matmul &) = delete;
    void run(const uint16_t * input_mk, float * output_mn);
    void run(const int8_t * input_mk, int32_t * output_mn);
    Statistics statistics() const;
    std::shared_ptr<const PackedWeights> packed_weights() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
