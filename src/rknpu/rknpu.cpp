#include "rk3588/rknpu.hpp"
#include "uapi.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace rk3588::npu {
namespace {

constexpr size_t tile_rows = 64;
constexpr size_t tile_columns = 128;
constexpr size_t tile_inner = 512;
constexpr size_t register_count = 45;
constexpr size_t command_words = (register_count + 5) & ~size_t(1);
constexpr size_t max_tasks = 4095;
constexpr size_t max_bytes = 768 * 1024 * 1024;
constexpr size_t max_weight_buffer_bytes = 16 * 1024 * 1024;
constexpr uint32_t iommu_domain = 2;

using Clock = std::chrono::steady_clock;

uint64_t elapsed_ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

[[noreturn]] void fail_system(const char * operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

void checked_ioctl(int descriptor, unsigned long request, void * argument, const char * operation) {
    if (ioctl(descriptor, request, argument) < 0) {
        fail_system(operation);
    }
}

void dma_barrier() {
#if defined(__aarch64__)
    asm volatile("dmb osh" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

size_t ceil_div(size_t value, size_t divisor) {
    return (value + divisor - 1) / divisor;
}

size_t page_bytes(size_t bytes) {
    return ceil_div(bytes, 4096) * 4096;
}

size_t inner_tile_width(Matmul::Type type, size_t inner) {
    if (type == Matmul::Type::fp16) return 512;
    if (inner == 0) return 64;
    return ceil_div(ceil_div(inner, ceil_div(inner, 2048)), 64) * 64;
}

template<typename Element, typename Reader>
void pack_weights(Element * packed, size_t columns, size_t inner, const Reader & read_row) {
    constexpr size_t column_group = 32 / sizeof(Element);
    const size_t block_inner = sizeof(Element) == 1 ? inner_tile_width(Matmul::Type::int8, inner) : tile_inner;
    const size_t block_elements = tile_columns * block_inner;
    const size_t inner_tiles = ceil_div(inner, block_inner);
    for (size_t column = 0; column < columns; ++column) {
        const auto * source = read_row(column);
        for (size_t channel = 0; channel < inner; channel += 32) {
            const size_t tile = (column / tile_columns) * inner_tiles + channel / block_inner;
            const size_t local_column = column % tile_columns;
            const size_t local_channel = channel % block_inner;
            const size_t offset = ((local_column / column_group) * (block_inner / 32) + local_channel / 32) * column_group * 32 +
                                  (local_column % column_group) * 32 + local_channel % 32;
            std::memcpy(packed + tile * block_elements + offset, source + channel,
                        std::min(size_t(32), inner - channel) * sizeof(Element));
        }
    }
}

uint64_t command(uint16_t target, uint16_t offset, uint32_t value) {
    return (uint64_t(target) << 48) | (uint64_t(value) << 16) | offset;
}

size_t encode(uint64_t * words, uint32_t rows, uint32_t input, uint32_t weights, uint32_t output, uint32_t core,
              Matmul::Type type = Matmul::Type::fp16, size_t block_inner = tile_inner, bool reuse_input = false) {
    const bool integer = type == Matmul::Type::int8;
    const size_t element_bytes = integer ? sizeof(int8_t) : sizeof(uint16_t);
    const size_t input_bytes = rows * block_inner;
    const uint32_t integer_banks = input_bytes <= 32768 ? 0xb1 : input_bytes <= 65536 ? 0xb3 : 0x84;
    size_t count = 0;
    const auto emit = [&](uint16_t target, uint16_t offset, uint32_t value) {
        words[count++] = command(target, offset, value);
    };
    emit(0x1001, 0x4004, 0xe | (core << 28));
    emit(0x0201, 0x100c, integer ? 0x20000000 : 0x20000120);
    emit(0x0201, 0x1010, (integer ? rows + 1 : 128) << 4);
    emit(0x0201, 0x1014, 9);
    emit(0x0201, 0x1020, (1 << 16) | rows);
    emit(0x0201, 0x1024, ((block_inner - 1) << 16) | block_inner);
    emit(0x0201, 0x1028, 1);
    emit(0x0201, 0x102c, rows);
    emit(0x0201, 0x1030, tile_columns * block_inner * element_bytes);
    emit(0x0201, 0x1034, block_inner * element_bytes);
    emit(0x0201, 0x1038, (1 << 24) | (1 << 16) | 128);
    emit(0x0201, 0x1040, (integer ? integer_banks : 0xb3) | (reuse_input ? 0x1000 : 0));
    emit(0x0201, 0x1044, block_inner / (integer ? 64 : 32));
    emit(0x0201, 0x104c, 0xb);
    for (uint16_t offset = 0x1050; offset <= 0x105c; offset += 4) {
        emit(0x0201, offset, 1 << 16);
    }
    emit(0x0201, 0x1070, input);
    emit(0x0201, 0x1078, 0xf000f);
    emit(0x0201, 0x107c, block_inner * element_bytes / 16);
    emit(0x0201, 0x1080, 0);
    emit(0x0201, 0x1084, (1 << 16) | rows);
    emit(0x0201, 0x1088, block_inner);
    emit(0x0201, 0x1110, weights);
    emit(0x0801, 0x3010, integer ? 1 : 0x201);
    emit(0x0801, 0x3014, (rows - 1) << 16);
    emit(0x0801, 0x3018, 127);
    emit(0x0801, 0x3030, 0);
    emit(0x1001, 0x400c, 0x1e4);
    emit(0x1001, 0x4010, integer ? 0x80000000 : 0xa8000002);
    emit(0x1001, 0x4020, output);
    emit(0x1001, 0x4024, 0x10);
    emit(0x1001, 0x4030, 0);
    emit(0x1001, 0x4034, rows - 1);
    emit(0x1001, 0x4038, 0x001f001f);
    emit(0x1001, 0x403c, 0x007f007f);
    emit(0x1001, 0x4040, 0x53);
    emit(0x1001, 0x4050, integer ? 0x7fc : 0x36e);
    emit(0x1001, 0x4058, 127);
    emit(0x1001, 0x405c, (rows - 1) << 16);
    emit(0x1001, 0x4060, 0x53);
    emit(0x1001, 0x4070, 0x383);
    emit(0x1001, 0x4084, integer ? 1 : 0);
    emit(0x1001, 0x40c0, integer ? 0x80 : 0x40);
    return count;
}

class Buffer {
public:
    Buffer(int descriptor, size_t bytes, bool kernel_mapping, bool iommu, bool cacheable = false) : descriptor_(descriptor) {
        allocation_.size = page_bytes(bytes);
        const uint32_t mapping_flags = kernel_mapping ? (1 << 3) | (iommu ? 1 << 1 : 0) :
                                       cacheable ? 1 << 1 : 1 << 2;
        allocation_.flags = mapping_flags | (iommu ? 1 : 0);
        allocation_.core_mask = 1;
        allocation_.iommu_domain_id = iommu ? iommu_domain : 0;
        checked_ioctl(descriptor_, abi::mem_create, &allocation_, "RKNPU_MEM_CREATE");
        try {
            if (allocation_.dma_addr > UINT32_MAX || allocation_.size == 0 ||
                allocation_.size - 1 > UINT32_MAX - allocation_.dma_addr) {
                throw std::runtime_error("NPU buffer exceeds the 32-bit DMA address range");
            }
            abi::MemMap mapping{allocation_.handle, 0, 0};
            checked_ioctl(descriptor_, abi::mem_map, &mapping, "RKNPU_MEM_MAP");
            data_ = mmap(nullptr, allocation_.size, PROT_READ | PROT_WRITE,
                         MAP_SHARED, descriptor_, static_cast<off_t>(mapping.offset));
            if (data_ == MAP_FAILED) {
                fail_system("mmap NPU buffer");
            }
            std::memset(data_, 0, allocation_.size);
        } catch (...) {
            release();
            throw;
        }
    }

    ~Buffer() { release(); }
    Buffer(const Buffer &) = delete;
    Buffer & operator=(const Buffer &) = delete;
    void * data() const { return data_; }
    uint64_t object() const { return allocation_.obj_addr; }
    size_t size() const { return allocation_.size; }
    void synchronize(uint32_t direction) const {
        abi::MemSync request{direction, 0, allocation_.obj_addr, 0, allocation_.size};
        checked_ioctl(descriptor_, abi::mem_sync, &request, "RKNPU_MEM_SYNC");
    }
    uint32_t dma(size_t offset = 0) const {
        if (offset >= allocation_.size) {
            throw std::out_of_range("NPU buffer DMA offset");
        }
        return static_cast<uint32_t>(allocation_.dma_addr + offset);
    }

private:
    void release() noexcept {
        if (data_ != MAP_FAILED) {
            munmap(data_, allocation_.size);
            data_ = MAP_FAILED;
        }
        if (allocation_.handle) {
            abi::MemDestroy destroy{allocation_.handle, 0, allocation_.obj_addr};
            ioctl(descriptor_, abi::mem_destroy, &destroy);
            allocation_.handle = 0;
        }
    }

    int descriptor_;
    abi::MemCreate allocation_{};
    void * data_ = MAP_FAILED;
};

}

struct Device::Impl {
    int descriptor = -1;
    DeviceInfo info{};
    std::mutex mutex;
    bool poisoned = false;

    ~Impl() {
        if (descriptor >= 0) {
            close(descriptor);
        }
    }
};

Device::Device() : impl_(std::make_shared<Impl>()) {
    std::ifstream compatible("/proc/device-tree/compatible", std::ios::binary);
    const std::string platforms{std::istreambuf_iterator<char>(compatible), {}};
    const std::string platform = std::string("rockchip,rk3588") + '\0';
    if (platforms.find(platform) == std::string::npos) {
        throw std::runtime_error("Only RK3588 with the RKNPU DRM driver is supported");
    }
    for (unsigned index = 0; index < 16; ++index) {
        const std::string path = "/dev/dri/card" + std::to_string(index);
        const int descriptor = open(path.c_str(), O_RDWR | O_CLOEXEC);
        if (descriptor < 0) {
            continue;
        }
        char name[32]{};
        abi::DrmVersion version{};
        version.name_len = sizeof(name) - 1;
        version.name = name;
        if (ioctl(descriptor, abi::drm_version, &version) == 0 && std::strcmp(name, "rknpu") == 0) {
            impl_->descriptor = descriptor;
            impl_->info.path = path;
            break;
        }
        close(descriptor);
    }
    if (impl_->descriptor < 0) {
        throw std::runtime_error("No accessible rknpu DRM node; check video/render permissions");
    }
    const auto query = [&](uint32_t flag) {
        abi::Action action{flag, 0};
        checked_ioctl(impl_->descriptor, abi::action, &action, "RKNPU_ACTION query");
        return action.value;
    };
    impl_->info.driver_version = query(1);
    if (impl_->info.driver_version != 908) {
        throw std::runtime_error("Only the validated RKNPU 0.9.8 ABI is enabled");
    }
    impl_->info.hardware_version = query(0);
    impl_->info.iommu = query(18) != 0;
}

const DeviceInfo & Device::info() const { return impl_->info; }

Statistics Matmul::requirements(size_t rows, size_t columns, size_t inner, Type type) {
    if (rows == 0 || columns == 0 || inner == 0 || rows > 65536 || columns > 262144 || inner > 65536) {
        throw std::invalid_argument("Matmul M/K must be in [1, 65536] and N in [1, 262144]");
    }
    const size_t block_inner = inner_tile_width(type, inner);
    const size_t count = ceil_div(rows, tile_rows) * ceil_div(columns, tile_columns) * ceil_div(inner, block_inner);
    const size_t weight_tiles = ceil_div(columns, tile_columns) * ceil_div(inner, block_inner);
    const size_t element_bytes = type == Type::int8 ? sizeof(int8_t) : sizeof(uint16_t);
    const size_t weight_bytes = page_bytes(weight_tiles * tile_columns * block_inner * element_bytes);
    const size_t total = weight_bytes +
                         page_bytes(ceil_div(inner, block_inner) * rows * block_inner * element_bytes) +
                         page_bytes(weight_tiles * rows * tile_columns * sizeof(float)) +
                         page_bytes(count * command_words * sizeof(uint64_t)) + page_bytes(count * sizeof(abi::Task));
    if (count > max_tasks || total > max_bytes) {
        throw std::invalid_argument("Matmul plan exceeds 4095 tasks or 768 MiB resident memory");
    }
    return {total, static_cast<uint32_t>(count), 0, 0, 0, weight_bytes};
}

struct Matmul::PackedWeights {
    std::shared_ptr<Device::Impl> device;
    Type type = Type::fp16;
    size_t columns, inner, column_tiles_per_buffer;
    std::vector<std::unique_ptr<Buffer>> buffers;
};

struct Matmul::Impl {
    std::shared_ptr<Device::Impl> device;
    size_t rows, columns, inner, row_tiles, column_tiles, inner_tiles, inner_width, tile_elements;
    Type type;
    size_t element_bytes;
    std::shared_ptr<const PackedWeights> weights;
    std::unique_ptr<Buffer> input, partial, commands, tasks;
    std::array<abi::SubcoreTask, 3> ranges{};
    size_t cores = 1;
    Statistics stats{};

    Impl(std::shared_ptr<Device::Impl> owner, size_t row_count, size_t column_count, size_t inner_count,
         const WeightRowReader & read_row, const Int8WeightRowReader & read_int8_row,
         std::shared_ptr<const PackedWeights> shared_weights, Type input_type, uint32_t core_mask)
        : device(std::move(owner)), rows(row_count), columns(column_count), inner(inner_count),
          row_tiles(ceil_div(rows, tile_rows)), column_tiles(ceil_div(columns, tile_columns)),
          inner_tiles(ceil_div(inner, inner_tile_width(input_type, inner))),
          inner_width(inner_tile_width(input_type, inner)), tile_elements(tile_columns * inner_width), type(input_type),
          element_bytes(type == Type::int8 ? sizeof(int8_t) : sizeof(uint16_t)) {
        if (!(type == Type::int8 ? bool(read_int8_row) : bool(read_row)) && !shared_weights) {
            throw std::invalid_argument("Matmul requires a weight row reader");
        }
        stats = Matmul::requirements(rows, columns, inner, type);
        const size_t count = stats.tasks_per_submit;
        if (core_mask != 1 && core_mask != 3 && core_mask != 7) {
            throw std::invalid_argument("Supported NPU core masks are 1, 3 and 7");
        }
        cores = std::min(count, size_t(core_mask == 7 ? 3 : core_mask == 3 ? 2 : 1));
        for (size_t core = 0; core < cores; ++core) {
            const size_t start = count * core / cores;
            const size_t end = count * (core + 1) / cores;
            ranges[core] = {static_cast<uint32_t>(start), static_cast<uint32_t>(end - start)};
        }
        const size_t weight_bytes = column_tiles * inner_tiles * tile_elements * element_bytes;
        const size_t input_bytes = inner_tiles * rows * inner_width * element_bytes;
        const size_t partial_bytes = column_tiles * inner_tiles * rows * tile_columns * sizeof(float);
        const size_t command_bytes = count * command_words * sizeof(uint64_t);
        const size_t task_bytes = count * sizeof(abi::Task);
        std::lock_guard<std::mutex> lock(device->mutex);
        if (device->poisoned) {
            throw std::runtime_error("NPU device is unavailable after a failed submission");
        }
        const int descriptor = device->descriptor;
        const auto allocation_start = Clock::now();
        std::shared_ptr<PackedWeights> created_weights;
        if (shared_weights) {
            weights = std::move(shared_weights);
        } else {
            created_weights = std::make_shared<PackedWeights>();
            created_weights->device = device;
            created_weights->type = type;
            created_weights->columns = columns;
            created_weights->inner = inner;
            created_weights->column_tiles_per_buffer = std::max(size_t(1), max_weight_buffer_bytes /
                (inner_tiles * tile_elements * element_bytes));
            for (size_t first_tile = 0; first_tile < column_tiles; first_tile += created_weights->column_tiles_per_buffer) {
                const size_t buffer_tiles = std::min(created_weights->column_tiles_per_buffer, column_tiles - first_tile);
                created_weights->buffers.push_back(std::make_unique<Buffer>(descriptor,
                    buffer_tiles * inner_tiles * tile_elements * element_bytes, false, device->info.iommu));
            }
            weights = created_weights;
        }
        input = std::make_unique<Buffer>(descriptor, input_bytes, false, device->info.iommu);
        partial = std::make_unique<Buffer>(descriptor, partial_bytes, false, device->info.iommu, true);
        commands = std::make_unique<Buffer>(descriptor, command_bytes, false, device->info.iommu);
        tasks = std::make_unique<Buffer>(descriptor, task_bytes, true, device->info.iommu);
        stats = {weight_bytes + input->size() + partial->size() + commands->size() + tasks->size(),
                 static_cast<uint32_t>(count), static_cast<uint32_t>((1 << cores) - 1), 0, 0, weight_bytes};
        stats.buffer_alloc_ns = elapsed_ns(allocation_start);

        if (created_weights) {
            const auto packing_start = Clock::now();
            size_t first_column = 0;
            for (const auto & buffer : created_weights->buffers) {
                const size_t buffer_columns = std::min(created_weights->column_tiles_per_buffer * tile_columns, columns - first_column);
                if (type == Type::int8) {
                    pack_weights(static_cast<int8_t *>(buffer->data()), buffer_columns, inner,
                                 [&](size_t column) { return read_int8_row(first_column + column); });
                } else {
                    pack_weights(static_cast<uint16_t *>(buffer->data()), buffer_columns, inner,
                                 [&](size_t column) { return read_row(first_column + column); });
                }
                first_column += buffer_columns;
            }
            stats.weight_pack_ns = elapsed_ns(packing_start);
        }

        const auto command_start = Clock::now();
        auto * config = static_cast<uint64_t *>(commands->data());
        auto * task = static_cast<abi::Task *>(tasks->data());
        size_t task_index = 0;
        for (size_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
            const size_t row_start = row_tile * tile_rows;
            const size_t height = std::min(tile_rows, rows - row_start);
            for (size_t inner_tile = 0; inner_tile < inner_tiles; ++inner_tile) {
                for (size_t column_tile = 0; column_tile < column_tiles; ++column_tile, ++task_index) {
                    const size_t weight_tile = column_tile * inner_tiles + inner_tile;
                    const size_t input_offset = (inner_tile * rows + row_start) * inner_width * element_bytes;
                    const size_t partial_offset = (weight_tile * rows + row_start) * tile_columns * sizeof(float);
                    uint64_t * words = config + task_index * command_words;
                    size_t core = 0;
                    while (core + 1 < cores && task_index >= ranges[core + 1].task_start) {
                        ++core;
                    }
                    const size_t amount = encode(words, height, input->dma(input_offset),
                                                weights->buffers[column_tile / weights->column_tiles_per_buffer]->dma(
                                                    ((column_tile % weights->column_tiles_per_buffer) * inner_tiles + inner_tile) *
                                                    tile_elements * element_bytes),
                                                partial->dma(partial_offset), core, type, inner_width,
                                                column_tile > 0 && task_index > ranges[core].task_start);
                    if (amount != register_count) {
                        throw std::logic_error("NPU register count mismatch");
                    }
                    const bool has_next = task_index + 1 < ranges[core].task_start + ranges[core].task_number;
                    words[amount] = has_next ? command(0x0101, 0x10, commands->dma((task_index + 1) * command_words * 8))
                                             : command(1, 0, 0);
                    words[amount + 1] = command(0x0101, 0x14, has_next ? ceil_div(register_count, 2) + 1 : 0);
                    words[amount + 2] = command(0x0041, 0, 0);
                    words[amount + 3] = command(0x0081, 8, 13);
                    task[task_index].enable_mask = 13;
                    task[task_index].int_mask = 0x300;
                    task[task_index].int_clear = 0x1ffff;
                    task[task_index].regcfg_amount = amount;
                    task[task_index].regcmd_addr = commands->dma(task_index * command_words * 8);
                }
            }
        }
        stats.command_build_ns = elapsed_ns(command_start);
    }

    template<typename Input, typename Output>
    void run(const Input * source, Output * destination) {
        if (!source || !destination) {
            throw std::invalid_argument("Matmul input and output must be non-null");
        }
        if (sizeof(Input) != element_bytes) {
            throw std::invalid_argument("Matmul input type differs from packed weights");
        }
        std::lock_guard<std::mutex> lock(device->mutex);
        if (device->poisoned) {
            throw std::runtime_error("NPU device is unavailable after a failed submission");
        }
        const auto packing_start = Clock::now();
        auto * packed = static_cast<Input *>(input->data());
        for (size_t inner_tile = 0; inner_tile < inner_tiles; ++inner_tile) {
            const size_t width = std::min(inner_width, inner - inner_tile * inner_width);
            for (size_t row = 0; row < rows; ++row) {
                std::memcpy(packed + (inner_tile * rows + row) * inner_width,
                            source + row * inner + inner_tile * inner_width, width * sizeof(Input));
            }
        }
        stats.last_input_pack_ns = elapsed_ns(packing_start);
        const auto submit_start = Clock::now();
        partial->synchronize(1);
        dma_barrier();
        abi::Submit request{};
        request.flags = 5;
        request.timeout = 3000;
        request.task_number = stats.tasks_per_submit;
        request.task_obj_addr = tasks->object();
        request.core_mask = stats.core_mask;
        request.fence_fd = -1;
        request.iommu_domain_id = device->info.iommu ? iommu_domain : 0;
        for (size_t core = 0; core < cores; ++core) {
            request.subcore_task[core + (cores == 3 ? 2 : 0)] = ranges[core];
        }
        if (ioctl(device->descriptor, abi::submit, &request) < 0) {
            device->poisoned = true;
            fail_system("RKNPU_SUBMIT (device disabled for this context)");
        }
        dma_barrier();
        if (request.task_counter != stats.tasks_per_submit) {
            device->poisoned = true;
            throw std::runtime_error("NPU submission completed fewer tasks than requested");
        }
        stats.last_submit_wait_ns = elapsed_ns(submit_start);
        ++stats.completed_submissions;
        stats.last_hardware_ns = request.hw_elapse_time;
        const auto output_start = Clock::now();
        partial->synchronize(2);
        const auto * result = static_cast<const Output *>(partial->data());
        std::fill_n(destination, rows * columns, Output{});
        for (size_t column_tile = 0; column_tile < column_tiles; ++column_tile) {
            const size_t width = std::min(tile_columns, columns - column_tile * tile_columns);
            for (size_t inner_tile = 0; inner_tile < inner_tiles; ++inner_tile) {
                for (size_t row = 0; row < rows; ++row) {
                    const Output * source_row = result + ((column_tile * inner_tiles + inner_tile) * rows + row) * tile_columns;
                    Output * destination_row = destination + row * columns + column_tile * tile_columns;
                    for (size_t column = 0; column < width; ++column) {
                        destination_row[column] += source_row[column];
                    }
                }
            }
        }
        stats.last_output_merge_ns = elapsed_ns(output_start);
    }
};

Matmul::Matmul(const Device & device, size_t rows, size_t columns, size_t inner, const uint16_t * weights_nk, uint32_t core_mask)
    : Matmul(device, rows, columns, inner,
             weights_nk ? WeightRowReader([weights_nk, inner](size_t column) { return weights_nk + column * inner; })
                        : WeightRowReader{}, core_mask) {}

Matmul::Matmul(const Device & device, size_t rows, size_t columns, size_t inner, const WeightRowReader & read_row, uint32_t core_mask)
    : impl_(std::make_unique<Impl>(device.impl_, rows, columns, inner, read_row, Int8WeightRowReader{}, nullptr, Type::fp16, core_mask)) {}

Matmul::Matmul(const Device & device, size_t rows, size_t columns, size_t inner, const int8_t * weights_nk, uint32_t core_mask)
    : Matmul(device, rows, columns, inner,
             weights_nk ? Int8WeightRowReader([weights_nk, inner](size_t column) { return weights_nk + column * inner; })
                        : Int8WeightRowReader{}, core_mask) {}

Matmul::Matmul(const Device & device, size_t rows, size_t columns, size_t inner, const Int8WeightRowReader & read_row, uint32_t core_mask)
    : impl_(std::make_unique<Impl>(device.impl_, rows, columns, inner, WeightRowReader{}, read_row, nullptr, Type::int8, core_mask)) {}

Matmul::Matmul(const std::shared_ptr<const PackedWeights> & weights, size_t rows, uint32_t core_mask) {
    if (!weights) throw std::invalid_argument("Matmul requires packed weights");
    impl_ = std::make_unique<Impl>(weights->device, rows, weights->columns, weights->inner,
                                   WeightRowReader{}, Int8WeightRowReader{}, weights, weights->type, core_mask);
}

Matmul::~Matmul() = default;

void Matmul::run(const uint16_t * input_mk, float * output_mn) {
    impl_->run(input_mk, output_mn);
}

void Matmul::run(const int8_t * input_mk, int32_t * output_mn) {
    impl_->run(input_mk, output_mn);
}

Statistics Matmul::statistics() const {
    std::lock_guard<std::mutex> lock(impl_->device->mutex);
    return impl_->stats;
}

std::shared_ptr<const Matmul::PackedWeights> Matmul::packed_weights() const {
    return impl_->weights;
}

}
