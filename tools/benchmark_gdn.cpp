#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static ggml_tensor * input_view(ggml_context *context, int64_t size, int64_t heads,
                               int64_t tokens, int64_t sequences, bool permuted) {
    auto *storage = ggml_new_tensor_4d(context, GGML_TYPE_F32, size,
                                      permuted ? tokens : heads,
                                      permuted ? heads : tokens, sequences);
    return permuted ? ggml_permute(context, storage, 0, 2, 1, 3) : storage;
}

static bool run_case(ggml_backend_t backend, const std::string &directory, bool record,
                     int index, int64_t size, int64_t heads, int64_t tokens,
                     int64_t sequences, int64_t snapshots, bool permuted, bool kda,
                     int threads) {
    auto *context = ggml_init({4 * 1024 * 1024, nullptr, true});
    if (!context) return false;
    auto *query = input_view(context, size, heads / 2, tokens, 1, permuted);
    auto *key = input_view(context, size, heads / 2, tokens, 1, permuted);
    auto *value = input_view(context, size, heads, tokens, sequences, permuted);
    auto *gate = ggml_new_tensor_4d(context, GGML_TYPE_F32, kda ? size : 1,
                                   heads, tokens, sequences);
    auto *beta = ggml_new_tensor_4d(context, GGML_TYPE_F32, 1, heads, tokens, sequences);
    auto *state = ggml_new_tensor_4d(context, GGML_TYPE_F32, size, size, heads, sequences);
    auto *output = ggml_gated_delta_net(context, query, key, value, gate, beta, state, snapshots);
    auto *graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer) {
        ggml_free(context);
        return false;
    }
    uint32_t random_state = 0x13572468;
    for (auto *tensor = ggml_get_first_tensor(context); tensor;
         tensor = ggml_get_next_tensor(context, tensor)) {
        if (tensor->view_src || tensor == output) continue;
        std::vector<float> values(ggml_nelements(tensor));
        for (auto &element : values) {
            random_state ^= random_state << 13;
            random_state ^= random_state >> 17;
            random_state ^= random_state << 5;
            element = (static_cast<int32_t>(random_state % 2001) - 1000) / 10000.0f;
            if (tensor == gate) element = -std::abs(element) - 0.001f;
            if (tensor == beta) element += 0.5f;
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    }
    std::vector<float> actual(ggml_nelements(output), 0.173f);
    ggml_backend_tensor_set(output, actual.data(), 0, ggml_nbytes(output));
    ggml_backend_cpu_set_n_threads(backend, threads);
    bool valid = true;
    std::vector<double> durations;
    for (int iteration = -2; iteration < 5; ++iteration) {
        const auto started = std::chrono::steady_clock::now();
        valid &= ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        const double elapsed = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - started).count();
        if (iteration >= 0) durations.push_back(elapsed);
    }
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
    valid &= std::all_of(actual.begin(), actual.end(), [](float value) { return std::isfinite(value); });
    const std::string path = directory + "/gdn-" + std::to_string(index) + ".bin";
    if (record) {
        std::ofstream reference(path, std::ios::binary);
        reference.write(reinterpret_cast<const char *>(actual.data()), ggml_nbytes(output));
        reference.close();
        valid &= static_cast<bool>(reference);
    } else {
        std::vector<float> expected(actual.size());
        std::ifstream reference(path, std::ios::binary);
        reference.read(reinterpret_cast<char *>(expected.data()), ggml_nbytes(output));
        valid &= static_cast<bool>(reference) && reference.peek() == std::ifstream::traits_type::eof();
        valid &= std::memcmp(actual.data(), expected.data(), ggml_nbytes(output)) == 0;
    }
    std::sort(durations.begin(), durations.end());
    std::cout << "{\"index\":" << index << ",\"head_size\":" << size << ",\"heads\":" << heads
              << ",\"tokens\":" << tokens << ",\"sequences\":" << sequences
              << ",\"snapshots\":" << snapshots << ",\"permuted\":" << (permuted ? "true" : "false")
              << ",\"kda\":" << (kda ? "true" : "false") << ",\"threads\":" << threads
              << ",\"median_us\":" << durations[durations.size() / 2]
              << ",\"reference_checked\":" << (record ? "false" : "true")
              << ",\"valid\":" << (valid ? "true" : "false") << "}\n";
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    return valid;
}

int main(int argc, char **argv) {
    if (argc != 3 || (std::string(argv[1]) != "--record" && std::string(argv[1]) != "--check")) {
        std::cerr << "Usage: benchmark_gdn --record|--check existing_reference_directory\n";
        return 2;
    }
    auto backend = ggml_backend_cpu_init();
    if (!backend) return 1;
    const bool record = std::string(argv[1]) == "--record";
    bool valid = true;
    int index = 0;
    for (int64_t size : {16, 33, 128}) {
        for (int64_t tokens : {0, 1, 2, 4, 5}) {
            for (int64_t sequences : {1, 2}) {
                for (int64_t snapshots : {1, 3, 4, 8}) {
                    for (bool permuted : {false, true}) {
                        for (bool kda : {false, true}) {
                            for (int threads : {1, 4}) {
                                valid &= run_case(backend, argv[2], record, index++, size, 4,
                                                  tokens, sequences, snapshots, permuted, kda, threads);
                            }
                        }
                    }
                }
            }
        }
    }
    for (int64_t tokens : {1, 64, 512}) {
        for (int threads : {1, 4}) {
            valid &= run_case(backend, argv[2], record, index++, 128, 16, tokens,
                              1, 1, true, false, threads);
        }
    }
    ggml_backend_free(backend);
    return valid ? 0 : 1;
}
