#include "rk3588/ggml-rknpu.h"
#include "rk3588/rknpu.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr size_t cache_limit = 256 * 1024 * 1024;
constexpr int64_t min_rows = 32;

bool integer_offload() {
    static const bool enabled = [] {
        const char * value = std::getenv("RK3588_NPU_W8A8");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

rk3588::npu::Matmul::Type matmul_type() {
    return integer_offload() ? rk3588::npu::Matmul::Type::int8 : rk3588::npu::Matmul::Type::fp16;
}

bool decode_offload() {
    static const bool enabled = [] {
        const char * value = std::getenv("RK3588_NPU_DECODE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

size_t cache_capacity() {
    static const size_t capacity = [] {
        const char * configured = std::getenv("RK3588_NPU_CACHE_MIB");
        if (!configured) return cache_limit;
        const std::string value(configured);
        size_t consumed = 0;
        const size_t mib = std::stoull(value, &consumed);
        if (consumed != value.size() || mib < 1 || mib > 16384) {
            throw std::invalid_argument("RK3588_NPU_CACHE_MIB must be an integer in 1..16384");
        }
        return mib * 1024 * 1024;
    }();
    return capacity;
}

using Clock = std::chrono::steady_clock;

uint64_t elapsed_ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void fp16_row(const float * source, uint16_t * destination, size_t count) {
    size_t offset = 0;
#if defined(__aarch64__)
    for (; offset + 4 <= count; offset += 4) {
        const auto values = vld1q_f32(source + offset);
        if (vminvq_u32(vceqq_f32(values, values)) == 0) {
            ggml_fp32_to_fp16_row(source + offset, destination + offset, 4);
        } else {
            vst1_u16(destination + offset, vreinterpret_u16_f16(vcvt_f16_f32(values)));
        }
    }
#endif
    ggml_fp32_to_fp16_row(source + offset, destination + offset, count - offset);
}

float int8_row(const float * source, int8_t * destination, size_t count) {
    float maximum = 0;
    size_t offset = 0;
#if defined(__aarch64__)
    auto maxima = vdupq_n_f32(0);
    for (; offset + 4 <= count; offset += 4) {
        const auto values = vabsq_f32(vld1q_f32(source + offset));
        if (vminvq_u32(vcleq_f32(values, vdupq_n_f32(std::numeric_limits<float>::max()))) == 0) {
            throw std::runtime_error("W8A8 requires finite operands");
        }
        maxima = vmaxq_f32(maxima, values);
    }
    maximum = vmaxvq_f32(maxima);
#endif
    for (size_t index = offset; index < count; ++index) {
        if (!std::isfinite(source[index])) throw std::runtime_error("W8A8 requires finite operands");
        maximum = std::max(maximum, std::abs(source[index]));
    }
    const float scale = std::max(maximum / 127.0f, maximum == 0 ? 0.0f : std::numeric_limits<float>::denorm_min());
    if (scale == 0) {
        std::fill_n(destination, count, int8_t{});
        return 0;
    }
    const double inverse = maximum < 127.0 * std::numeric_limits<float>::denorm_min() ? 1.0 / scale : 127.0 / maximum;
    offset = 0;
#if defined(__aarch64__)
    for (; offset + 4 <= count; offset += 4) {
        const auto values = vld1q_f32(source + offset);
        const auto lower = vcvtaq_s64_f64(vmulq_n_f64(vcvt_f64_f32(vget_low_f32(values)), inverse));
        const auto upper = vcvtaq_s64_f64(vmulq_n_f64(vcvt_f64_f32(vget_high_f32(values)), inverse));
        const auto integers = vminq_s32(vdupq_n_s32(127), vmaxq_s32(vdupq_n_s32(-127),
            vcombine_s32(vqmovn_s64(lower), vqmovn_s64(upper))));
        const auto packed = vqmovn_s16(vcombine_s16(vqmovn_s32(integers), vdup_n_s16(0)));
        const uint32_t bytes = vget_lane_u32(vreinterpret_u32_s8(packed), 0);
        std::memcpy(destination + offset, &bytes, sizeof(bytes));
    }
#endif
    for (size_t index = offset; index < count; ++index) {
        destination[index] = static_cast<int8_t>(std::clamp(std::round(source[index] * inverse), -127.0, 127.0));
    }
    return scale;
}

void add_profile(rk3588_npu_profile & total, const rk3588_npu_profile & delta) {
    total.weight_uploads += delta.weight_uploads;
    total.weight_reuses += delta.weight_reuses;
    total.plan_create_ns += delta.plan_create_ns;
    total.weight_convert_ns += delta.weight_convert_ns;
    total.weight_pack_ns += delta.weight_pack_ns;
    total.buffer_alloc_ns += delta.buffer_alloc_ns;
    total.command_build_ns += delta.command_build_ns;
    total.input_convert_ns += delta.input_convert_ns;
    total.input_pack_ns += delta.input_pack_ns;
    total.submit_wait_ns += delta.submit_wait_ns;
    total.hardware_ns += delta.hardware_ns;
    total.output_merge_ns += delta.output_merge_ns;
}

struct Counters {
    std::atomic<uint64_t> submissions{0}, tasks{0}, cache_hits{0}, cache_misses{0}, resident_bytes{0}, quantized_submissions{0};
    rk3588_npu_stats snapshot() const {
        return {submissions.load(), tasks.load(), cache_hits.load(), cache_misses.load(),
                resident_bytes.load(), quantized_submissions.load()};
    }
};

Counters global_counters;
std::mutex profile_mutex;
rk3588_npu_profile global_profile{};

rk3588_npu_stats global_statistics() { return global_counters.snapshot(); }

rk3588_npu_profile global_profiling() {
    std::lock_guard<std::mutex> lock(profile_mutex);
    return global_profile;
}

struct Stamp {
    std::atomic<uint64_t> version{0};
};

struct HostBuffer {
    void * data = nullptr;
    std::shared_ptr<Stamp> stamp = std::make_shared<Stamp>();
    ~HostBuffer() { std::free(data); }
};

ggml_backend_buffer_type_t buffer_type();
ggml_backend_dev_t device();
ggml_backend_reg_t registry();

HostBuffer & host_buffer(ggml_backend_buffer_t buffer) {
    return *static_cast<HostBuffer *>(buffer->context);
}

ggml_backend_buffer_t allocate_buffer(ggml_backend_buffer_type_t type, size_t bytes) {
    try {
        auto storage = std::make_unique<HostBuffer>();
        if (posix_memalign(&storage->data, 64, std::max(size_t(64), bytes)) != 0) {
            return nullptr;
        }
        ggml_backend_buffer_i iface{};
        iface.free_buffer = [](ggml_backend_buffer_t buffer) { delete &host_buffer(buffer); };
        iface.get_base = [](ggml_backend_buffer_t buffer) { return host_buffer(buffer).data; };
        iface.set_tensor = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * source, size_t offset, size_t size) {
            std::memcpy(static_cast<char *>(tensor->data) + offset, source, size);
            ++host_buffer(buffer).stamp->version;
        };
        iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * tensor, void * output, size_t offset, size_t size) {
            std::memcpy(output, static_cast<const char *>(tensor->data) + offset, size);
        };
        iface.memset_tensor = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
            std::memset(static_cast<char *>(tensor->data) + offset, value, size);
            ++host_buffer(buffer).stamp->version;
        };
        iface.clear = [](ggml_backend_buffer_t buffer, uint8_t value) {
            std::memset(host_buffer(buffer).data, value, buffer->size);
            ++host_buffer(buffer).stamp->version;
        };
        iface.reset = [](ggml_backend_buffer_t buffer) { ++host_buffer(buffer).stamp->version; };
        auto * result = ggml_backend_buffer_init(type, iface, storage.get(), bytes);
        if (result) {
            storage.release();
        }
        return result;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "RK3588-NPU buffer: %s\n", error.what());
        return nullptr;
    }
}

ggml_backend_buffer_type_t buffer_type() {
    static ggml_backend_buffer_type type = [] {
        ggml_backend_buffer_type result{};
        result.device = device();
        result.iface.get_name = [](ggml_backend_buffer_type_t) { return "RK3588-NPU-Host"; };
        result.iface.alloc_buffer = allocate_buffer;
        result.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(64); };
        result.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
        return result;
    }();
    return &type;
}

bool supports(const ggml_tensor * op) {
    if (op->op == GGML_OP_NONE || op->op == GGML_OP_VIEW || op->op == GGML_OP_RESHAPE ||
        op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {
        return true;
    }
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32) {
        return false;
    }
    const auto * weights = op->src[0];
    const auto * input = op->src[1];
    if (!weights || !input ||
        (weights->type != GGML_TYPE_F16 && (!ggml_is_quantized(weights->type) || !ggml_get_type_traits(weights->type)->to_float)) ||
        input->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(weights) || !ggml_is_matrix(input) || !ggml_is_matrix(op) ||
        !ggml_is_contiguous(weights) || !ggml_is_contiguous(input) || !ggml_is_contiguous(op) ||
        weights->ne[0] != input->ne[0] || op->ne[0] != weights->ne[1] || op->ne[1] != input->ne[1]) {
        return false;
    }
    const bool placement_query = weights->buffer && weights->buffer->size == 0 &&
                                 ggml_backend_buffer_get_type(weights->buffer) == buffer_type();
    if (weights->buffer && (ggml_backend_buffer_get_type(weights->buffer) != buffer_type() ||
                           (!placement_query && ggml_backend_buffer_get_usage(weights->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS))) {
        return false;
    }
    if (!placement_query && input->ne[1] < (decode_offload() ? 1 : min_rows)) {
        return false;
    }
    if (op->op_params[0] != GGML_PREC_UNDEFINED || op->op_params[1] != 0 ||
        (op->op_params[3] != GGML_PREC_UNDEFINED && op->op_params[3] != GGML_PREC_F16)) {
        return false;
    }
    if (integer_offload() && op->op_params[3] != GGML_PREC_UNDEFINED) return false;
    try {
        const size_t rows = placement_query ? 1 : input->ne[1];
        const auto required = rk3588::npu::Matmul::requirements(rows, weights->ne[1], weights->ne[0], matmul_type());
        const size_t conversion_bytes = integer_offload() ? weights->ne[0] * (sizeof(int8_t) + sizeof(float)) :
            weights->type == GGML_TYPE_F16 ? 0 : weights->ne[0] * (sizeof(uint16_t) + sizeof(float));
        const size_t execution_bytes = integer_offload() ? rows * weights->ne[0] + rows * (weights->ne[1] + 1) * sizeof(float) +
            weights->ne[1] * sizeof(float) : rows * weights->ne[0] * sizeof(uint16_t);
        return required.resident_bytes + execution_bytes + conversion_bytes <= cache_capacity();
    } catch (...) {
        return false;
    }
}

struct WeightEntry {
    std::weak_ptr<Stamp> stamp;
    uint64_t version;
    const void * source;
    ggml_type type;
    size_t columns, inner, bytes, cached_plans;
    std::shared_ptr<const rk3588::npu::Matmul::PackedWeights> packed;
    std::vector<float> scales;
};

struct Entry {
    std::shared_ptr<WeightEntry> weights;
    size_t rows, bytes;
    uint64_t age;
    std::unique_ptr<rk3588::npu::Matmul> plan;
    std::vector<uint16_t> input;
    std::vector<int8_t> integer_input;
    std::vector<int32_t> integer_output;
    std::vector<float> scales;
};

struct Backend {
    rk3588::npu::Device hardware;
    const size_t capacity = cache_capacity();
    std::mutex mutex;
    std::vector<Entry> cache;
    rk3588_npu_stats stats{};
    rk3588_npu_profile profile{};
    uint64_t clock = 0;

    ~Backend() { global_counters.resident_bytes -= stats.resident_bytes; }

    void record_profile(const rk3588_npu_profile & delta) {
        add_profile(profile, delta);
        std::lock_guard<std::mutex> lock(profile_mutex);
        add_profile(global_profile, delta);
    }

    std::vector<Entry>::iterator erase_plan(std::vector<Entry>::iterator entry) {
        size_t bytes = entry->bytes;
        if (--entry->weights->cached_plans == 0) bytes += entry->weights->bytes;
        stats.resident_bytes -= bytes;
        global_counters.resident_bytes -= bytes;
        return cache.erase(entry);
    }

    Entry & plan_for(const ggml_tensor * op) {
        const auto * weights = op->src[0];
        const size_t rows = op->ne[1];
        const size_t columns = op->ne[0];
        const size_t inner = weights->ne[0];
        if (!weights->buffer || ggml_backend_buffer_get_type(weights->buffer) != buffer_type()) {
            throw std::runtime_error("NPU weights must use the versioned RK3588-NPU-Host buffer");
        }
        auto stamp = host_buffer(weights->buffer).stamp;
        const uint64_t version = stamp->version.load();
        for (auto & entry : cache) {
            const auto & stored = *entry.weights;
            if (entry.rows == rows && stored.source == weights->data && stored.version == version &&
                stored.type == weights->type && stored.columns == columns && stored.inner == inner &&
                stored.stamp.lock() == stamp) {
                ++stats.cache_hits;
                ++global_counters.cache_hits;
                entry.age = ++clock;
                return entry;
            }
        }
        for (auto entry = cache.begin(); entry != cache.end();) {
            const auto live = entry->weights->stamp.lock();
            if (!live || live->version.load() != entry->weights->version) {
                entry = erase_plan(entry);
            } else {
                ++entry;
            }
        }
        std::shared_ptr<WeightEntry> shared_weights;
        for (auto & entry : cache) {
            const auto & stored = *entry.weights;
            if (stored.source == weights->data && stored.version == version &&
                stored.type == weights->type && stored.columns == columns && stored.inner == inner &&
                stored.stamp.lock() == stamp) {
                shared_weights = entry.weights;
            }
        }
        const auto creation_start = Clock::now();
        const auto required = rk3588::npu::Matmul::requirements(rows, columns, inner, matmul_type());
        const size_t bytes = required.resident_bytes - required.weight_bytes +
            (integer_offload() ? rows * inner + rows * (columns + 1) * sizeof(float) : rows * inner * sizeof(uint16_t));
        const size_t weight_bytes = required.weight_bytes + (integer_offload() ? columns * sizeof(float) : 0);
        const size_t conversion_bytes = shared_weights ? 0 : integer_offload() ? inner * (sizeof(int8_t) + sizeof(float)) :
            weights->type == GGML_TYPE_F16 ? 0 : inner * (sizeof(uint16_t) + sizeof(float));
        while (stats.resident_bytes + bytes + conversion_bytes +
               (shared_weights && shared_weights->cached_plans ? 0 : weight_bytes) > capacity) {
            auto oldest = std::min_element(cache.begin(), cache.end(), [](const Entry & left, const Entry & right) {
                return left.age < right.age;
            });
            erase_plan(oldest);
        }
        rk3588_npu_profile delta{};
        std::unique_ptr<rk3588::npu::Matmul> plan;
        if (shared_weights) {
            plan = std::make_unique<rk3588::npu::Matmul>(shared_weights->packed, rows);
            delta.weight_reuses = 1;
        } else if (integer_offload()) {
            std::vector<float> row(inner), scales(columns);
            std::vector<int8_t> converted(inner);
            const auto * traits = ggml_get_type_traits(weights->type);
            const rk3588::npu::Matmul::Int8WeightRowReader read_row = [&](size_t column) {
                const auto conversion_start = Clock::now();
                const auto * source = static_cast<const char *>(weights->data) + column * weights->nb[1];
                traits->to_float(source, row.data(), inner);
                scales[column] = int8_row(row.data(), converted.data(), inner);
                delta.weight_convert_ns += elapsed_ns(conversion_start);
                return converted.data();
            };
            plan = std::make_unique<rk3588::npu::Matmul>(hardware, rows, columns, inner, read_row);
            shared_weights = std::make_shared<WeightEntry>(WeightEntry{
                stamp, version, weights->data, weights->type, columns, inner, weight_bytes, 0,
                plan->packed_weights(), std::move(scales)});
            delta.weight_uploads = 1;
        } else {
            const bool quantized = ggml_is_quantized(weights->type);
            const auto * traits = ggml_get_type_traits(weights->type);
            std::vector<uint16_t> converted(quantized ? inner : 0);
            std::vector<float> row(quantized ? inner : 0);
            const auto read_row = [&](size_t column) -> const uint16_t * {
                const auto * source = static_cast<const char *>(weights->data) + column * weights->nb[1];
                if (!quantized) return reinterpret_cast<const uint16_t *>(source);
                const auto conversion_start = Clock::now();
                traits->to_float(source, row.data(), inner);
                fp16_row(row.data(), converted.data(), inner);
                delta.weight_convert_ns += elapsed_ns(conversion_start);
                return converted.data();
            };
            plan = std::make_unique<rk3588::npu::Matmul>(hardware, rows, columns, inner, read_row);
            shared_weights = std::make_shared<WeightEntry>(WeightEntry{
                stamp, version, weights->data, weights->type, columns, inner, required.weight_bytes, 0, plan->packed_weights(), {}});
            delta.weight_uploads = 1;
        }
        const auto timing = plan->statistics();
        delta.buffer_alloc_ns = timing.buffer_alloc_ns;
        delta.weight_pack_ns = timing.weight_pack_ns - delta.weight_convert_ns;
        delta.command_build_ns = timing.command_build_ns;
        Entry entry{shared_weights, rows, bytes, ++clock, std::move(plan), {}, {}, {}, {}};
        if (integer_offload()) {
            entry.integer_input.resize(rows * inner);
            entry.integer_output.resize(rows * columns);
            entry.scales.resize(rows);
        } else {
            entry.input.resize(rows * inner);
        }
        cache.push_back(std::move(entry));
        const size_t added_bytes = bytes + (shared_weights->cached_plans++ ? 0 : shared_weights->bytes);
        stats.resident_bytes += added_bytes;
        global_counters.resident_bytes += added_bytes;
        ++stats.cache_misses;
        ++global_counters.cache_misses;
        delta.plan_create_ns = elapsed_ns(creation_start);
        record_profile(delta);
        return cache.back();
    }
};

enum ggml_status compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & state = *static_cast<Backend *>(backend->context);
    std::lock_guard<std::mutex> lock(state.mutex);
    try {
        for (int index = 0; index < ggml_graph_n_nodes(graph); ++index) {
            if (!supports(ggml_graph_node(graph, index))) {
                throw std::runtime_error("Unsupported operation reached the NPU graph");
            }
        }
        for (int index = 0; index < ggml_graph_n_nodes(graph); ++index) {
            const auto * op = ggml_graph_node(graph, index);
            if (op->op != GGML_OP_MUL_MAT) {
                continue;
            }
            if (!op->data || !op->src[0]->data || !op->src[1]->data) {
                throw std::runtime_error("Unallocated NPU tensor");
            }
            auto & entry = state.plan_for(op);
            rk3588_npu_profile delta{};
            const auto conversion_start = Clock::now();
            if (integer_offload()) {
                for (size_t row = 0; row < entry.rows; ++row) {
                    entry.scales[row] = int8_row(static_cast<const float *>(op->src[1]->data) + row * entry.weights->inner,
                                               entry.integer_input.data() + row * entry.weights->inner, entry.weights->inner);
                }
            } else {
                fp16_row(static_cast<const float *>(op->src[1]->data), entry.input.data(), entry.input.size());
            }
            delta.input_convert_ns = elapsed_ns(conversion_start);
            if (integer_offload()) {
                entry.plan->run(entry.integer_input.data(), entry.integer_output.data());
                const auto scaling_start = Clock::now();
                auto * output = static_cast<float *>(op->data);
                for (size_t row = 0; row < entry.rows; ++row) {
                    for (size_t column = 0; column < entry.weights->columns; ++column) {
                        const size_t offset = row * entry.weights->columns + column;
                        output[offset] = entry.integer_output[offset] * (entry.scales[row] * entry.weights->scales[column]);
                    }
                }
                delta.output_merge_ns = elapsed_ns(scaling_start);
            } else {
                entry.plan->run(entry.input.data(), static_cast<float *>(op->data));
            }
            ++state.stats.submissions;
            const auto timing = entry.plan->statistics();
            const size_t tasks = timing.tasks_per_submit;
            state.stats.tasks += tasks;
            ++global_counters.submissions;
            global_counters.tasks += tasks;
            if (ggml_is_quantized(op->src[0]->type)) {
                ++state.stats.quantized_submissions;
                ++global_counters.quantized_submissions;
            }
            delta.input_pack_ns = timing.last_input_pack_ns;
            delta.submit_wait_ns = timing.last_submit_wait_ns;
            delta.hardware_ns = static_cast<uint64_t>(std::max(int64_t(0), timing.last_hardware_ns));
            delta.output_merge_ns += timing.last_output_merge_ns;
            state.record_profile(delta);
        }
        return GGML_STATUS_SUCCESS;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "RK3588-NPU graph: %s\n", error.what());
        return GGML_STATUS_FAILED;
    }
}

rk3588_npu_stats statistics(ggml_backend_t backend) {
    auto & state = *static_cast<Backend *>(backend->context);
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.stats;
}

rk3588_npu_profile profiling(ggml_backend_t backend) {
    auto & state = *static_cast<Backend *>(backend->context);
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.profile;
}

ggml_backend_t initialize(ggml_backend_dev_t dev, const char *) {
    try {
        auto state = std::make_unique<Backend>();
        ggml_backend_i iface{};
        iface.get_name = [](ggml_backend_t) { return "RK3588-NPU"; };
        iface.free = [](ggml_backend_t backend) { delete static_cast<Backend *>(backend->context); delete backend; };
        iface.graph_compute = compute;
        static ggml_guid guid = {0x36, 0x58, 0x88, 0x26, 0x10, 0x20, 0x41, 0x6b, 0x93, 0x51, 0x19, 0x12, 0x46, 0x71, 0x62, 0xa3};
        auto backend = std::make_unique<ggml_backend>(ggml_backend{&guid, iface, dev, state.get()});
        state.release();
        return backend.release();
    } catch (const std::exception & error) {
        std::fprintf(stderr, "RK3588-NPU init: %s\n", error.what());
        return nullptr;
    }
}

ggml_backend_dev_t device() {
    static ggml_backend_device dev = [] {
        ggml_backend_device result{};
        result.reg = registry();
        auto & iface = result.iface;
        iface.get_name = [](ggml_backend_dev_t) { return "RK3588-NPU"; };
        iface.get_description = [](ggml_backend_dev_t) { return "RK3588 experimental FP16 Matmul / RKNPU 0.9.8"; };
        iface.get_memory = [](ggml_backend_dev_t, size_t * available, size_t * total) { *available = *total = 0; };
        iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
        iface.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
            *props = {};
            props->name = dev->iface.get_name(dev);
            props->description = dev->iface.get_description(dev);
            props->type = GGML_BACKEND_DEVICE_TYPE_ACCEL;
            dev->iface.get_memory(dev, &props->memory_free, &props->memory_total);
        };
        iface.init_backend = initialize;
        iface.get_buffer_type = [](ggml_backend_dev_t) { return buffer_type(); };
        iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * op) { return supports(op); };
        iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t type) { return type == buffer_type(); };
        iface.offload_op = [](ggml_backend_dev_t, const ggml_tensor * op) {
            return op->op == GGML_OP_MUL_MAT && op->ne[1] >= 32 && supports(op);
        };
        return result;
    }();
    return &dev;
}

ggml_backend_reg_t registry() {
    static ggml_backend_reg reg = [] {
        ggml_backend_reg result{};
        result.api_version = GGML_BACKEND_API_VERSION;
        result.iface.get_name = [](ggml_backend_reg_t) { return "RK3588-NPU"; };
        result.iface.get_device_count = [](ggml_backend_reg_t) {
            static const bool enabled = [] {
                const char * option = std::getenv("RK3588_NPU_FP16");
                if (!integer_offload() && (!option || std::strcmp(option, "1") != 0)) {
                    return false;
                }
                try {
                    const rk3588::npu::Device hardware;
                    return true;
                } catch (const std::exception & error) {
                    std::fprintf(stderr, "RK3588-NPU unavailable: %s\n", error.what());
                    return false;
                }
            }();
            return size_t(enabled ? 1 : 0);
        };
        result.iface.get_device = [](ggml_backend_reg_t, size_t index) { return index == 0 ? device() : nullptr; };
        result.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (std::strcmp(name, "rk3588_npu_global_stats") == 0) {
                return reinterpret_cast<void *>(global_statistics);
            }
            if (std::strcmp(name, "rk3588_npu_global_profile") == 0) {
                return reinterpret_cast<void *>(global_profiling);
            }
            if (std::strcmp(name, "rk3588_npu_get_profile") == 0) {
                return reinterpret_cast<void *>(profiling);
            }
            return std::strcmp(name, "rk3588_npu_get_stats") == 0 ? reinterpret_cast<void *>(statistics) : nullptr;
        };
        return result;
    }();
    return &reg;
}

}

GGML_BACKEND_DL_IMPL(registry)
