#include "rk3588/ggml-rknpu.h"
#include "rk3588/rknpu.hpp"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    const char * integer_option = std::getenv("RK3588_NPU_W8A8");
    const bool integer = integer_option && std::string(integer_option) == "1";
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: RK3588_NPU_FP16=1 probe_ggml_rknpu BACKEND_DIRECTORY [f16|q8_0|q4_0|q4_k|q6_k]\n";
        return 2;
    }
    ggml_type weight_type = GGML_TYPE_F16;
    if (argc == 3) {
        bool found = false;
        for (const auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
            std::string label(ggml_type_name(type));
            std::transform(label.begin(), label.end(), label.begin(), [](unsigned char value) { return std::tolower(value); });
            if (std::string(argv[2]) == label) {
                weight_type = type;
                found = true;
            }
        }
        if (!found) return 2;
    }
    const std::string module = std::string(argv[1]) + "/libggml-rknpu.so";
    ggml_backend_load(module.c_str());
    ggml_backend_load_all_from_path(argv[1]);
    auto npu = ggml_backend_init_by_name("RK3588-NPU", nullptr);
    auto cpu = ggml_backend_init_by_name("CPU", nullptr);
    if (!npu || !cpu) {
        std::cerr << "Both the opted-in NPU module and CPU module must be available\n";
        ggml_backend_free(npu);
        ggml_backend_free(cpu);
        return 1;
    }
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(npu));
    auto stats = reinterpret_cast<rk3588_npu_get_stats_fn>(ggml_backend_reg_get_proc_address(reg, "rk3588_npu_get_stats"));
    auto profile = reinterpret_cast<rk3588_npu_get_profile_fn>(ggml_backend_reg_get_proc_address(reg, "rk3588_npu_get_profile"));
    auto * weight_context = ggml_init({1024 * 1024, nullptr, true});
    auto * context = ggml_init({1024 * 1024, nullptr, true});
    constexpr std::array<int64_t, 2> row_counts{33, 65};
    constexpr int64_t columns = 137;
    const int64_t inner = weight_type == GGML_TYPE_F16 ? 263 : 512;
    auto * weights = ggml_new_tensor_2d(weight_context, weight_type, inner, columns);
    auto * bias = ggml_new_tensor_1d(context, GGML_TYPE_F32, columns);
    std::array<ggml_tensor *, 2> inputs{}, products{}, outputs{};
    std::array<ggml_cgraph *, 2> graphs{};
    for (size_t slot = 0; slot < row_counts.size(); ++slot) {
        inputs[slot] = ggml_new_tensor_2d(context, GGML_TYPE_F32, inner, row_counts[slot]);
        products[slot] = ggml_mul_mat(context, weights, inputs[slot]);
        outputs[slot] = ggml_add(context, products[slot], bias);
        graphs[slot] = ggml_new_graph(context);
        ggml_build_forward_expand(graphs[slot], outputs[slot]);
        ggml_set_input(inputs[slot]);
        ggml_set_output(outputs[slot]);
    }
    auto weight_buffer = ggml_backend_alloc_ctx_tensors(weight_context, npu);
    auto input_buffer = ggml_backend_alloc_ctx_tensors(context, npu);
    if (weight_buffer) {
        ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    ggml_backend_t backends[] = {npu, cpu};
    auto scheduler = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    bool valid = stats && profile && weight_buffer && input_buffer && scheduler;
    std::vector<float> source_weights(columns * inner), decoded_weights(columns * inner);
    std::vector<uint8_t> encoded_weights(ggml_nbytes(weights));
    std::vector<ggml_fp16_t> weight_data(columns * inner);
    std::vector<float> input_data(row_counts.back() * inner), bias_data(columns, 0.25f), actual(row_counts.back() * columns);
    for (size_t index = 0; index < weight_data.size(); ++index) {
        source_weights[index] = (static_cast<int>((index * 37 + 11) % 101) - 50) / 64.0f;
    }
    const auto upload = [&] {
        if (weight_type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(source_weights.data(), reinterpret_cast<ggml_fp16_t *>(encoded_weights.data()), source_weights.size());
        } else {
            valid &= ggml_quantize_chunk(weight_type, source_weights.data(), encoded_weights.data(),
                                         0, columns, inner, nullptr) == encoded_weights.size();
        }
        ggml_get_type_traits(weight_type)->to_float(encoded_weights.data(), decoded_weights.data(), decoded_weights.size());
        ggml_fp32_to_fp16_row(decoded_weights.data(), weight_data.data(), weight_data.size());
        ggml_backend_tensor_set(weights, encoded_weights.data(), 0, ggml_nbytes(weights));
    };
    if (valid) {
        upload();
        ggml_backend_tensor_set(bias, bias_data.data(), 0, ggml_nbytes(bias));
        for (size_t slot = 0; slot < row_counts.size(); ++slot) {
            valid &= ggml_backend_supports_op(npu, products[slot]) && !ggml_backend_supports_op(npu, outputs[slot]);
            ggml_prec_set_src(products[slot], GGML_PREC_F32, 1);
            valid &= !ggml_backend_supports_op(npu, products[slot]);
            ggml_prec_set_src(products[slot], GGML_PREC_F16, 1);
            if (integer) {
                valid &= !ggml_backend_supports_op(npu, products[slot]);
                ggml_prec_set_src(products[slot], GGML_PREC_UNDEFINED, 1);
            }
        }
    }
    float max_error = 0;
    for (size_t iteration = 0; iteration < 6 && valid; ++iteration) {
        const size_t slot = iteration % row_counts.size();
        const int64_t rows = row_counts[slot];
        for (size_t index = 0; index < input_data.size(); ++index) {
            input_data[index] = (static_cast<int>((index * 29 + iteration * 17 + 3) % 97) - 48) / 63.0f;
        }
        if (iteration == 3) {
            source_weights[0] = 0.75f;
            upload();
        }
        ggml_backend_sched_reset(scheduler);
        ggml_backend_sched_set_tensor_backend(scheduler, products[slot], npu);
        ggml_backend_sched_set_tensor_backend(scheduler, outputs[slot], cpu);
        ggml_backend_tensor_set(inputs[slot], input_data.data(), 0, ggml_nbytes(inputs[slot]));
        valid = ggml_backend_sched_graph_compute(scheduler, graphs[slot]) == GGML_STATUS_SUCCESS;
        if (!valid) {
            break;
        }
        ggml_backend_tensor_get(outputs[slot], actual.data(), 0, ggml_nbytes(outputs[slot]));
        std::vector<int8_t> integer_input(integer ? rows * inner : 0), integer_weights(integer ? columns * inner : 0);
        std::vector<float> input_scales(integer ? rows : 0), weight_scales(integer ? columns : 0);
        const auto quantize = [&](const float * source, int8_t * target, float & scale) {
            float maximum = 0;
            for (int64_t channel = 0; channel < inner; ++channel) maximum = std::max(maximum, std::abs(source[channel]));
            scale = std::max(maximum / 127, maximum == 0 ? 0.0f : std::numeric_limits<float>::denorm_min());
            const double inverse = maximum == 0 ? 0 : maximum < 127.0 * std::numeric_limits<float>::denorm_min() ? 1.0 / scale : 127.0 / maximum;
            for (int64_t channel = 0; channel < inner; ++channel) {
                target[channel] = static_cast<int8_t>(std::clamp(std::round(source[channel] * inverse), -127.0, 127.0));
            }
        };
        if (integer) {
            for (int64_t row = 0; row < rows; ++row) quantize(input_data.data() + row * inner, integer_input.data() + row * inner, input_scales[row]);
            for (int64_t column = 0; column < columns; ++column) quantize(decoded_weights.data() + column * inner, integer_weights.data() + column * inner, weight_scales[column]);
        }
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t column = 0; column < columns; ++column) {
                float expected = 0.25f;
                if (integer) {
                    int32_t total = 0;
                    for (int64_t channel = 0; channel < inner; ++channel) total += int32_t(integer_input[row * inner + channel]) * integer_weights[column * inner + channel];
                    expected += total * (input_scales[row] * weight_scales[column]);
                } else {
                    for (int64_t channel = 0; channel < inner; ++channel) {
                        expected += ggml_fp16_to_fp32(ggml_fp32_to_fp16(input_data[row * inner + channel])) *
                                    ggml_fp16_to_fp32(weight_data[column * inner + channel]);
                    }
                }
                const float value = actual[row * columns + column];
                max_error = std::max(max_error, std::abs(value - expected));
                valid &= std::isfinite(value) && std::abs(value - expected) <= 0.002f + 0.002f * std::abs(expected);
            }
        }
    }
    const auto counters = stats ? stats(npu) : rk3588_npu_stats{};
    const auto timing = profile ? profile(npu) : rk3588_npu_profile{};
    const auto type = integer ? rk3588::npu::Matmul::Type::int8 : rk3588::npu::Matmul::Type::fp16;
    const auto first = rk3588::npu::Matmul::requirements(row_counts[0], columns, inner, type);
    const auto second = rk3588::npu::Matmul::requirements(row_counts[1], columns, inner, type);
    const size_t expected_bytes = first.resident_bytes + second.resident_bytes - first.weight_bytes +
        (integer ? (row_counts[0] + row_counts[1]) * (inner + (columns + 1) * sizeof(float)) + columns * sizeof(float) :
                   (row_counts[0] + row_counts[1]) * inner * sizeof(uint16_t));
    valid &= counters.submissions == 6 && counters.tasks == 3 * (first.tasks_per_submit + second.tasks_per_submit) &&
             counters.cache_hits == 2 && counters.cache_misses == 4;
    valid &= counters.quantized_submissions == (weight_type == GGML_TYPE_F16 ? 0 : 6);
    valid &= counters.resident_bytes == expected_bytes && timing.weight_uploads == 2 && timing.weight_reuses == 2;
    valid &= timing.plan_create_ns >= timing.buffer_alloc_ns + timing.weight_convert_ns +
                                     timing.weight_pack_ns + timing.command_build_ns;
    valid &= (timing.weight_convert_ns > 0) == (integer || weight_type != GGML_TYPE_F16);
    std::cout << "{\"ggml_hybrid_verified\":" << (valid ? "true" : "false")
              << ",\"weight_type\":\"" << ggml_type_name(weight_type) << "\""
              << ",\"npu_submissions\":" << counters.submissions << ",\"npu_tasks\":" << counters.tasks
              << ",\"quantized_submissions\":" << counters.quantized_submissions
              << ",\"cache_hits\":" << counters.cache_hits << ",\"cache_misses\":" << counters.cache_misses
              << ",\"weight_uploads\":" << timing.weight_uploads << ",\"weight_reuses\":" << timing.weight_reuses
              << ",\"plan_create_ms\":" << timing.plan_create_ns * 1e-6
              << ",\"weight_convert_ms\":" << timing.weight_convert_ns * 1e-6
              << ",\"weight_pack_ms\":" << timing.weight_pack_ns * 1e-6
              << ",\"buffer_alloc_ms\":" << timing.buffer_alloc_ns * 1e-6
              << ",\"command_build_ms\":" << timing.command_build_ns * 1e-6
              << ",\"input_convert_ms\":" << timing.input_convert_ns * 1e-6
              << ",\"input_pack_ms\":" << timing.input_pack_ns * 1e-6
              << ",\"submit_wait_ms\":" << timing.submit_wait_ns * 1e-6
              << ",\"hardware_ms\":" << timing.hardware_ns * 1e-6
              << ",\"output_merge_ms\":" << timing.output_merge_ns * 1e-6
              << ",\"resident_bytes\":" << counters.resident_bytes << ",\"max_abs_error\":" << max_error
              << ",\"activation_mode\":\"" << (integer ? "dynamic-w8a8" : "explicit-fp16") << "\"}" << std::endl;
    ggml_backend_sched_free(scheduler);
    ggml_backend_buffer_free(input_buffer);
    ggml_backend_buffer_free(weight_buffer);
    ggml_free(context);
    ggml_free(weight_context);
    ggml_backend_free(npu);
    ggml_backend_free(cpu);
    return valid ? 0 : 1;
}
