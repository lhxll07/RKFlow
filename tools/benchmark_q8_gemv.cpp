#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct packed_block {
    uint16_t scales[4];
    int8_t weights[128];
};

struct activation_block {
    uint16_t scale;
    int8_t values[32];
};

static_assert(sizeof(packed_block) == 136);
static_assert(sizeof(activation_block) == 34);

using kernel_function = void (*)(int, float *, size_t, const void *, const void *, int, int);

struct module {
    void * handle;
    kernel_function kernel;
    kernel_function gemm;

    explicit module(const char * path) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(dlerror());
        kernel = reinterpret_cast<kernel_function>(dlsym(handle, "ggml_gemv_q8_0_4x4_q8_0"));
        gemm = reinterpret_cast<kernel_function>(dlsym(handle, "ggml_gemm_q8_0_4x4_q8_0"));
        if (!kernel || !gemm) {
            dlclose(handle);
            throw std::runtime_error("missing Q8 GEMV/GEMM kernel export");
        }
    }

    ~module() { dlclose(handle); }
    module(const module &) = delete;
    module & operator=(const module &) = delete;
};

static float half_value(uint16_t bits) {
    _Float16 value;
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<float>(value);
}

static uint32_t random_value(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

struct workload {
    int inputs;
    int outputs;
    std::vector<packed_block> weights;
    std::vector<activation_block> activation;

    workload(int input_count, int output_count, int pattern) : inputs(input_count), outputs(output_count),
        weights(size_t(input_count / 32) * (output_count / 4)), activation(input_count / 32) {
        uint32_t state = 0x3588u + input_count + output_count;
        const std::array<uint16_t, 12> scales = {
            0x0000, 0x8000, 0x0001, 0x8001, 0x0400, 0x1400,
            0x3000, 0x3c00, 0xbc00, 0x4a26, 0x7bff, 0xfbff};
        const std::array<int8_t, 4> extrema = {-128, -127, 0, 127};
        for (auto & block : weights) {
            for (auto & scale : block.scales) scale = scales[random_value(state) % scales.size()];
            for (auto & value : block.weights) {
                value = pattern < 4 ? extrema[pattern] : int8_t(int(random_value(state) >> 24) - 128);
            }
        }
        for (auto & block : activation) {
            block.scale = scales[random_value(state) % scales.size()];
            for (auto & value : block.values) {
                value = pattern < 4 ? extrema[pattern] : int8_t(int(random_value(state) >> 24) - 128);
            }
        }
    }

    std::vector<float> oracle() const {
        std::vector<float> result(outputs, 0.0f);
        for (int output = 0; output < outputs; ++output) {
            for (int block = 0; block < inputs / 32; ++block) {
                const auto & packed = weights[size_t(output / 4) * (inputs / 32) + block];
                int32_t dot = 0;
                for (int input = 0; input < 32; ++input) {
                    dot += int32_t(packed.weights[(input / 4) * 16 + (output % 4) * 4 + input % 4]) *
                           int32_t(activation[block].values[input]);
                }
                const float scale = half_value(packed.scales[output % 4]) * half_value(activation[block].scale);
                result[output] = std::fma(float(dot), scale, result[output]);
            }
        }
        return result;
    }
};

static bool check_case(const module & baseline, const module & candidate, const workload & work) {
    const auto expected = work.oracle();
    for (const auto * implementation : {&baseline, &candidate}) {
        for (int partitions : {1, 4}) {
            std::vector<float> actual(work.outputs + 8, -12345.0f);
            for (int partition = 0; partition < partitions; ++partition) {
                const int begin = (work.outputs / 4) * partition / partitions * 4;
                const int end = (work.outputs / 4) * (partition + 1) / partitions * 4;
                if (begin == end) continue;
                implementation->kernel(work.inputs, actual.data() + 4 + begin, work.outputs * sizeof(float),
                    work.weights.data() + size_t(begin / 4) * (work.inputs / 32),
                    work.activation.data(), 1, end - begin);
            }
            if (std::memcmp(actual.data() + 4, expected.data(), expected.size() * sizeof(float))) return false;
            for (int guard = 0; guard < 4; ++guard) {
                if (actual[guard] != -12345.0f || actual[work.outputs + 4 + guard] != -12345.0f) return false;
            }
        }
    }
    return true;
}

static bool check_gemm_case(const module & candidate, workload work, int rows, const module * gemm_reference = nullptr) {
    const int blocks = work.inputs / 32;
    const int stride = work.outputs + 8;
    std::vector<packed_block> activation(size_t(rows / 4) * blocks);
    std::vector<float> expected(size_t(rows) * work.outputs);
    uint32_t state = 0x47656d6du;
    for (int row = 0; row < rows; ++row) {
        if (row) {
            for (auto & block : work.activation) {
                for (auto & value : block.values) {
                    value = int8_t(int(random_value(state) >> 24) - 128);
                }
            }
        }
        if (!gemm_reference) {
            const auto oracle = work.oracle();
            std::copy(oracle.begin(), oracle.end(), expected.begin() + size_t(row) * work.outputs);
        }
        for (int block = 0; block < blocks; ++block) {
            auto & packed = activation[size_t(row / 4) * blocks + block];
            packed.scales[row % 4] = work.activation[block].scale;
            for (int input = 0; input < 32; ++input) {
                packed.weights[(input / 4) * 16 + (row % 4) * 4 + input % 4] = work.activation[block].values[input];
            }
        }
    }
    if (gemm_reference) {
        gemm_reference->gemm(work.inputs, expected.data(), work.outputs, work.weights.data(), activation.data(), rows, work.outputs);
    }
    for (int partitions : {1, 4}) {
        std::vector<float> actual(size_t(rows) * stride + 8, -12345.0f);
        for (int partition = 0; partition < partitions; ++partition) {
            const int begin = (work.outputs / 4) * partition / partitions * 4;
            const int end = (work.outputs / 4) * (partition + 1) / partitions * 4;
            if (begin == end) continue;
            candidate.gemm(work.inputs, actual.data() + 4 + begin, stride,
                           work.weights.data() + size_t(begin / 4) * blocks,
                           activation.data(), rows, end - begin);
        }
        for (int row = 0; row < rows; ++row) {
            if (std::memcmp(actual.data() + 4 + size_t(row) * stride,
                            expected.data() + size_t(row) * work.outputs, work.outputs * sizeof(float))) return false;
        }
        for (size_t index = 0; index < actual.size(); ++index) {
            const bool output = index >= 4 && index < 4 + size_t(rows) * stride &&
                                (index - 4) % stride < static_cast<size_t>(work.outputs);
            if (!output && actual[index] != -12345.0f) return false;
        }
    }
    return true;
}

__attribute__((noinline)) static uint64_t read_weights(const void * data, size_t bytes) {
    const auto * source = static_cast<const uint8_t *>(data);
    uint8x16_t checksum_0 = vdupq_n_u8(0);
    uint8x16_t checksum_1 = vdupq_n_u8(0);
    uint8x16_t checksum_2 = vdupq_n_u8(0);
    uint8x16_t checksum_3 = vdupq_n_u8(0);
    size_t offset = 0;
    for (; offset + 64 <= bytes; offset += 64) {
        const uint8x16x4_t loaded = vld1q_u8_x4(source + offset);
        checksum_0 = veorq_u8(checksum_0, loaded.val[0]);
        checksum_1 = veorq_u8(checksum_1, loaded.val[1]);
        checksum_2 = veorq_u8(checksum_2, loaded.val[2]);
        checksum_3 = veorq_u8(checksum_3, loaded.val[3]);
    }
    const auto combined = vreinterpretq_u64_u8(veorq_u8(veorq_u8(checksum_0, checksum_1),
                                                     veorq_u8(checksum_2, checksum_3)));
    uint64_t checksum = vgetq_lane_u64(combined, 0) ^ vgetq_lane_u64(combined, 1);
    for (; offset < bytes; ++offset) checksum ^= source[offset];
    asm volatile("" : "+r"(checksum) : : "memory");
    return checksum;
}

class worker_pool {
    const workload & work;
    std::vector<std::thread> workers;
    std::vector<float> result;
    std::array<uint64_t, 8> checksums{};
    pthread_barrier_t start;
    pthread_barrier_t finish;
    kernel_function kernel = nullptr;
    int iterations = 0;
    bool stopping = false;
    bool stream = false;

public:
    worker_pool(const workload & value, int threads) : work(value), result(value.outputs) {
        if (pthread_barrier_init(&start, nullptr, threads + 1) ||
            pthread_barrier_init(&finish, nullptr, threads + 1)) throw std::runtime_error("barrier init");
        for (int worker = 0; worker < threads; ++worker) {
            workers.emplace_back([&, worker, threads] {
                cpu_set_t affinity;
                CPU_ZERO(&affinity);
                CPU_SET(worker < 4 ? 4 + worker : worker - 4, &affinity);
                if (pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity)) std::abort();
                const int total_units = threads == 8 ? 12 : threads;
                const int first_unit = threads == 8 ? (worker < 4 ? worker * 2 : worker + 4) : worker;
                const int units = threads == 8 && worker < 4 ? 2 : 1;
                const int begin = (work.outputs / 4) * first_unit / total_units * 4;
                const int end = (work.outputs / 4) * (first_unit + units) / total_units * 4;
                const auto * weights = work.weights.data() + size_t(begin / 4) * (work.inputs / 32);
                while (true) {
                    pthread_barrier_wait(&start);
                    if (stopping) break;
                    uint64_t checksum = 0;
                    for (int iteration = 0; iteration < iterations; ++iteration) {
                        if (stream) {
                            checksum ^= read_weights(weights, size_t(end - begin) * (work.inputs / 32) * 34);
                        } else {
                            kernel(work.inputs, result.data() + begin, work.outputs * sizeof(float),
                                   weights, work.activation.data(), 1, end - begin);
                        }
                    }
                    checksums[worker] = checksum;
                    pthread_barrier_wait(&finish);
                }
            });
        }
    }

    ~worker_pool() {
        stopping = true;
        pthread_barrier_wait(&start);
        for (auto & worker : workers) worker.join();
        pthread_barrier_destroy(&start);
        pthread_barrier_destroy(&finish);
    }

    double measure(kernel_function function, int count, bool read_only = false) {
        kernel = function;
        iterations = count;
        stream = read_only;
        const auto started = std::chrono::steady_clock::now();
        pthread_barrier_wait(&start);
        pthread_barrier_wait(&finish);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count() / count;
    }

    const std::vector<float> & output() const { return result; }
};

int main(int argc, char ** argv) {
    try {
        if (argc != 4 || (std::string(argv[3]) != "check" && std::string(argv[3]) != "check-gemm" && std::string(argv[3]) != "bench" &&
                          std::string(argv[3]) != "threads")) {
            throw std::runtime_error("usage: benchmark_q8_gemv BASELINE_SO CANDIDATE_SO check|check-gemm|bench|threads");
        }
        module baseline(argv[1]);
        module candidate(argv[2]);
        if (std::string(argv[3]) == "check-gemm") {
            int cases = 0;
            int baseline_mismatches = 0;
            int preservation_cases = 0;
            for (int inputs : {32, 64, 96, 1024, 3584, 8192, 12288}) {
                for (int outputs : {4, 8, 12, 28, 128}) {
                    for (int rows : {4, 8}) {
                        for (int pattern = 0; pattern < 5; ++pattern) {
                            workload work(inputs, outputs, pattern);
                            baseline_mismatches += !check_gemm_case(baseline, work, rows);
                            if (!check_gemm_case(candidate, work, rows)) {
                                throw std::runtime_error("GEMM oracle mismatch: " + std::to_string(inputs) + "," +
                                                         std::to_string(outputs) + "," + std::to_string(rows) + "," +
                                                         std::to_string(pattern));
                            }
                            ++cases;
                        }
                    }
                    for (int rows : {16, 32}) {
                        for (int pattern = 0; pattern < 5; ++pattern) {
                            if (!check_gemm_case(candidate, workload(inputs, outputs, pattern), rows, &baseline)) {
                                throw std::runtime_error("large-M GEMM changed");
                            }
                            ++preservation_cases;
                        }
                    }
                }
            }
            std::cout << "{\"gemm_cases\":" << cases << ",\"large_m_preservation_cases\":" << preservation_cases
                      << ",\"bitwise_equal\":true,\"baseline_mismatched_cases\":"
                      << baseline_mismatches << "}\n";
            return 0;
        }
        if (std::string(argv[3]) == "check") {
            int cases = 0;
            for (int inputs : {32, 64, 96, 1024, 3584, 8192, 12288}) {
                for (int outputs : {4, 8, 12, 28, 128}) {
                    for (int pattern = 0; pattern < 5; ++pattern) {
                        if (!check_case(baseline, candidate, workload(inputs, outputs, pattern))) {
                            throw std::runtime_error("oracle mismatch: " + std::to_string(inputs) + "," +
                                                     std::to_string(outputs) + "," + std::to_string(pattern));
                        }
                        ++cases;
                    }
                }
            }
            std::cout << "{\"cases\":" << cases << ",\"bitwise_equal\":true,\"guard_checks\":true}\n";
            return 0;
        }
        const bool heterogeneous = std::string(argv[3]) == "threads";
        const std::vector<std::array<int, 2>> shapes = heterogeneous ?
            std::vector<std::array<int, 2>>{{1024, 248320}} :
            std::vector<std::array<int, 2>>{{1024, 1024}, {1024, 6144}, {3584, 1024},
                                           {8192, 1024}, {1024, 248320}};
        for (const auto & shape : shapes) {
            workload work(shape[0], shape[1], 4);
            std::vector<float> cross_thread_reference;
            int thread_batch = 0;
            for (int threads : heterogeneous ? std::vector<int>{4, 8, 8, 4} : std::vector<int>{1, 4}) {
                worker_pool pool(work, threads);
                const size_t bytes = work.weights.size() * sizeof(packed_block);
                const int iterations = int(std::clamp<size_t>(268435456 / bytes, 3, 200));
                pool.measure(baseline.kernel, 2);
                const auto expected = pool.output();
                if (cross_thread_reference.empty()) cross_thread_reference = expected;
                if (std::memcmp(expected.data(), cross_thread_reference.data(), expected.size() * sizeof(float))) {
                    throw std::runtime_error("cross-thread output mismatch");
                }
                pool.measure(candidate.kernel, 2);
                if (std::memcmp(expected.data(), pool.output().data(), expected.size() * sizeof(float))) {
                    throw std::runtime_error("parallel output mismatch");
                }
                for (int repetition = 0; repetition < 3; ++repetition) {
                    for (int order : {0, 1, 1, 0, 2}) {
                        const double elapsed = pool.measure(order == 1 ? candidate.kernel : baseline.kernel,
                                                            iterations, order == 2);
                        std::cout << "{\"inputs\":" << work.inputs << ",\"outputs\":" << work.outputs
                                  << ",\"threads\":" << threads << ",\"thread_batch\":" << thread_batch
                                  << ",\"repetition\":" << repetition
                                  << ",\"variant\":\"" << (order == 0 ? "baseline" : order == 1 ? "candidate" : "stream")
                                  << "\",\"iterations\":" << iterations << ",\"weight_bytes\":" << bytes
                                  << ",\"us\":" << elapsed << ",\"read_GBps\":" << bytes / elapsed / 1000 << "}\n";
                    }
                    std::cout.flush();
                }
                ++thread_batch;
            }
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
