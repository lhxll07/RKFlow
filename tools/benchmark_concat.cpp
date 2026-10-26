#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

struct ConcatInput {
    ggml_tensor *storage;
    ggml_tensor *view;
};

static ConcatInput make_input(ggml_context *context, ggml_type type,
                              std::array<int64_t, 4> shape, int layout) {
    if (layout == 1) {
        std::swap(shape[0], shape[1]);
        auto *storage = ggml_new_tensor(context, type, 4, shape.data());
        return {storage, ggml_permute(context, storage, 1, 0, 2, 3)};
    }
    if (layout == 2) {
        auto padded = shape;
        padded[0] += 3;
        padded[1] += 2;
        padded[2] += 1;
        auto *storage = ggml_new_tensor(context, type, 4, padded.data());
        auto *view = ggml_view_4d(context, storage, shape[0], shape[1], shape[2], shape[3],
                                  storage->nb[1], storage->nb[2], storage->nb[3], sizeof(uint32_t));
        return {storage, view};
    }
    auto *storage = ggml_new_tensor(context, type, 4, shape.data());
    return {storage, storage};
}

static bool run_case(ggml_backend_t backend, ggml_type type,
                     const std::array<int64_t, 4> &shape, int64_t second_extent,
                     int axis, int first_layout, int second_layout, int threads, int iterations) {
    auto *context = ggml_init({4 * 1024 * 1024, nullptr, true});
    if (!context) return false;
    auto second_shape = shape;
    second_shape[axis] = second_extent;
    ConcatInput inputs[] = {make_input(context, type, shape, first_layout),
                            make_input(context, type, second_shape, second_layout)};
    auto *output = ggml_concat(context, inputs[0].view, inputs[1].view, axis);
    auto *graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer) {
        ggml_free(context);
        return false;
    }
    uint32_t random_state = 0x12345678;
    for (auto &input : inputs) {
        std::vector<uint32_t> values(ggml_nbytes(input.storage) / sizeof(uint32_t));
        for (auto &value : values) {
            random_state ^= random_state << 13;
            random_state ^= random_state >> 17;
            random_state ^= random_state << 5;
            value = random_state;
        }
        ggml_backend_tensor_set(input.storage, values.data(), 0, ggml_nbytes(input.storage));
    }
    const size_t elements = ggml_nelements(output);
    std::vector<uint32_t> expected(elements), actual(elements);
    for (size_t element = 0; element < elements; ++element) {
        size_t remaining = element;
        std::array<int64_t, 4> indices{};
        for (size_t dimension = 0; dimension < indices.size(); ++dimension) {
            indices[dimension] = remaining % output->ne[dimension];
            remaining /= output->ne[dimension];
        }
        const int source_index = indices[axis] < shape[axis] ? 0 : 1;
        if (source_index) indices[axis] -= shape[axis];
        const auto *source = inputs[source_index].view;
        size_t offset = 0;
        for (size_t dimension = 0; dimension < indices.size(); ++dimension) {
            offset += indices[dimension] * source->nb[dimension];
        }
        std::memcpy(&expected[element], static_cast<const char *>(source->data) + offset,
                    sizeof(uint32_t));
    }
    ggml_backend_cpu_set_n_threads(backend, threads);
    bool valid = true;
    std::vector<double> durations;
    for (int iteration = -2; iteration < iterations; ++iteration) {
        const auto started = std::chrono::steady_clock::now();
        valid &= ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        const double elapsed = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - started).count();
        if (iteration >= 0) durations.push_back(elapsed);
    }
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
    valid &= actual == expected;
    std::sort(durations.begin(), durations.end());
    std::cout << "{\"type\":\"" << ggml_type_name(type) << "\",\"axis\":" << axis
              << ",\"shape\":[" << shape[0] << ',' << shape[1] << ',' << shape[2] << ',' << shape[3]
              << "],\"second_extent\":" << second_extent << ",\"first_layout\":" << first_layout
              << ",\"second_layout\":" << second_layout << ",\"threads\":" << threads
              << ",\"iterations\":" << iterations << ",\"median_us\":" << durations[durations.size() / 2]
              << ",\"bitwise_equal\":" << (valid ? "true" : "false") << "}\n";
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    return valid;
}

int main() {
    auto backend = ggml_backend_cpu_init();
    if (!backend) return 1;
    bool valid = true;
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_I32}) {
        for (int axis : {0, 1, 2, 3}) {
            for (int threads : {1, 2, 4}) {
                for (const auto &layouts : {std::array<int, 2>{0, 0}, {0, 1}, {1, 0}, {2, 2}}) {
                    valid &= run_case(backend, type, {11, 13, 3, 2}, 7, axis,
                                      layouts[0], layouts[1], threads, 5);
                }
            }
        }
    }
    for (int64_t tokens : {1, 64, 512}) {
        for (int threads : {1, 4}) {
            valid &= run_case(backend, GGML_TYPE_F32, {3, 6144, 1, 1}, tokens,
                              0, 0, 1, threads, 15);
        }
    }
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_I32}) {
        for (int64_t rows : {1, 3, 4, 15, 16, 17, 129}) {
            for (int64_t prefix : {3, 9}) {
                for (int threads : {1, 2, 4}) {
                    valid &= run_case(backend, type, {prefix, rows, 1, 1}, 17,
                                      0, 0, 1, threads, 3);
                }
            }
        }
    }
    ggml_backend_free(backend);
    return valid ? 0 : 1;
}
