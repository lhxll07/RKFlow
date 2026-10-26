#include "rk3588/rknpu.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

uint16_t half_bits(float value) {
    const _Float16 half = static_cast<_Float16>(value);
    uint16_t bits;
    std::memcpy(&bits, &half, sizeof(bits));
    return bits;
}

float half_value(uint16_t bits) {
    _Float16 half;
    std::memcpy(&half, &bits, sizeof(bits));
    return static_cast<float>(half);
}

size_t number(const char * text, size_t maximum) {
    size_t consumed = 0;
    const std::string value(text);
    const size_t parsed = std::stoull(value, &consumed);
    if (consumed != value.size() || parsed == 0 || parsed > maximum) {
        throw std::invalid_argument("Invalid positive dimension or iteration count");
    }
    return parsed;
}

void run_case(const rk3588::npu::Device & device, size_t rows, size_t columns, size_t inner, size_t iterations, uint32_t core_mask) {
    rk3588::npu::Matmul::requirements(rows, columns, inner);
    if (rows * columns * inner > 128 * 1024 * 1024) {
        throw std::invalid_argument("Probe CPU oracle is limited to 128M multiply-adds per iteration");
    }
    std::vector<uint16_t> weights(columns * inner);
    std::vector<uint16_t> input(rows * inner);
    std::vector<float> output(rows * columns);
    for (size_t index = 0; index < weights.size(); ++index) {
        const int value = static_cast<int>((index * 37 + index / 7 + 11) % 101) - 50;
        weights[index] = half_bits(value / 64.0f);
    }
    const auto plan_start = std::chrono::steady_clock::now();
    rk3588::npu::Matmul plan(device, rows, columns, inner, weights.data(), core_mask);
    const double prepare_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - plan_start).count();
    double elapsed_us = 0;
    double hardware_us = 0;
    float max_error = 0;
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        for (size_t index = 0; index < input.size(); ++index) {
            const int value = static_cast<int>((index * 29 + index / 5 + iteration * 17 + 3) % 97) - 48;
            input[index] = half_bits(value / 64.0f);
        }
        std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
        const auto start = std::chrono::steady_clock::now();
        plan.run(input.data(), output.data());
        elapsed_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        hardware_us += plan.statistics().last_hardware_ns / 1000.0;
        for (size_t row = 0; row < rows; ++row) {
            for (size_t column = 0; column < columns; ++column) {
                float expected = 0;
                for (size_t channel = 0; channel < inner; ++channel) {
                    expected += half_value(input[row * inner + channel]) * half_value(weights[column * inner + channel]);
                }
                const float actual = output[row * columns + column];
                const float error = std::abs(actual - expected);
                max_error = std::max(max_error, error);
                if (!std::isfinite(actual) || error > 0.002f + 0.002f * std::abs(expected)) {
                    std::cerr << "Mismatch row=" << row << " column=" << column
                              << " actual=" << actual << " expected=" << expected << '\n';
                    throw std::runtime_error("NPU Matmul numeric verification failed");
                }
            }
        }
    }
    const auto stats = plan.statistics();
    if (stats.completed_submissions != iterations) {
        throw std::runtime_error("Submission accounting mismatch");
    }
    std::cout << "{\"rows\":" << rows << ",\"columns\":" << columns << ",\"inner\":" << inner
              << ",\"submissions\":" << stats.completed_submissions << ",\"tasks_per_submit\":" << stats.tasks_per_submit
              << ",\"core_mask\":" << stats.core_mask
              << ",\"resident_bytes\":" << stats.resident_bytes << ",\"prepare_ms\":" << prepare_ms
              << ",\"mean_run_us\":" << elapsed_us / iterations << ",\"mean_hardware_us\":" << hardware_us / iterations
              << ",\"max_abs_error\":" << max_error << ",\"verified\":true}" << std::endl;
}

void run_int8_case(const rk3588::npu::Device & device, size_t rows, size_t columns, size_t inner, size_t iterations, uint32_t core_mask) {
    rk3588::npu::Matmul::requirements(rows, columns, inner, rk3588::npu::Matmul::Type::int8);
    if (rows * columns * inner > 128 * 1024 * 1024) {
        throw std::invalid_argument("Probe CPU oracle is limited to 128M multiply-adds per iteration");
    }
    std::vector<int8_t> weights(columns * inner), input(rows * inner);
    std::vector<int32_t> output(rows * columns);
    for (size_t index = 0; index < weights.size(); ++index) {
        weights[index] = static_cast<int>((index * 37 + index / 7 + 11) % 256) - 128;
    }
    const auto plan_start = std::chrono::steady_clock::now();
    rk3588::npu::Matmul plan(device, rows, columns, inner, weights.data(), core_mask);
    const double prepare_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - plan_start).count();
    double elapsed_us = 0;
    double hardware_us = 0;
    int64_t max_error = 0;
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        for (size_t index = 0; index < input.size(); ++index) {
            input[index] = static_cast<int>((index * 29 + index / 5 + iteration * 17 + 3) % 256) - 128;
        }
        std::fill(output.begin(), output.end(), std::numeric_limits<int32_t>::min());
        const auto start = std::chrono::steady_clock::now();
        plan.run(input.data(), output.data());
        elapsed_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        hardware_us += plan.statistics().last_hardware_ns / 1000.0;
        for (size_t row = 0; row < rows; ++row) {
            for (size_t column = 0; column < columns; ++column) {
                int32_t expected = 0;
                for (size_t channel = 0; channel < inner; ++channel) {
                    expected += int32_t(input[row * inner + channel]) * weights[column * inner + channel];
                }
                const int32_t actual = output[row * columns + column];
                const int64_t error = std::abs(int64_t(actual) - expected);
                max_error = std::max(max_error, error);
                if (error) {
                    std::cerr << "Mismatch row=" << row << " column=" << column
                              << " actual=" << actual << " expected=" << expected << '\n';
                    throw std::runtime_error("NPU INT8 Matmul numeric verification failed");
                }
            }
        }
    }
    const auto stats = plan.statistics();
    if (stats.completed_submissions != iterations) throw std::runtime_error("Submission accounting mismatch");
    std::cout << "{\"precision\":\"int8\",\"rows\":" << rows << ",\"columns\":" << columns << ",\"inner\":" << inner
              << ",\"submissions\":" << stats.completed_submissions << ",\"tasks_per_submit\":" << stats.tasks_per_submit
              << ",\"core_mask\":" << stats.core_mask << ",\"weight_bytes\":" << stats.weight_bytes
              << ",\"resident_bytes\":" << stats.resident_bytes << ",\"prepare_ms\":" << prepare_ms
              << ",\"mean_run_us\":" << elapsed_us / iterations << ",\"mean_hardware_us\":" << hardware_us / iterations
              << ",\"max_abs_error\":" << max_error << ",\"verified\":true}" << std::endl;
}

}

int main(int argc, char ** argv) {
    try {
        const bool integer = argc > 1 && std::strcmp(argv[1], "--int8") == 0;
        if (integer) {
            --argc;
            ++argv;
        }
        if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
            std::cout << "probe_rknpu [--int8] [--info | ROWS COLUMNS INNER [ITERATIONS [CORE_MASK]]]\n"
                         "probe_rknpu [--int8] --plan ROWS COLUMNS INNER (no device needed)\n"
                         "Default: six numeric cases with changing inputs and resident weights.\n";
            return 0;
        }
        if (argc == 5 && std::strcmp(argv[1], "--plan") == 0) {
            const auto required = rk3588::npu::Matmul::requirements(number(argv[2], 65536), number(argv[3], 262144), number(argv[4], 65536),
                integer ? rk3588::npu::Matmul::Type::int8 : rk3588::npu::Matmul::Type::fp16);
            std::cout << "{\"resident_bytes\":" << required.resident_bytes
                      << ",\"weight_bytes\":" << required.weight_bytes
                      << ",\"tasks_per_submit\":" << required.tasks_per_submit << "}\n";
            return 0;
        }
        if (argc != 1 && argc != 4 && argc != 5 && argc != 6 && !(argc == 2 && std::strcmp(argv[1], "--info") == 0)) {
            throw std::invalid_argument("Usage: probe_rknpu [--int8] [--info | ROWS COLUMNS INNER [ITERATIONS [CORE_MASK]]]");
        }
        std::vector<std::array<size_t, 3>> shapes;
        const size_t iterations = argc >= 5 ? number(argv[4], 10000) : 3;
        const uint32_t core_mask = argc == 6 ? number(argv[5], 7) : 7;
        if (argc >= 4) {
            shapes.push_back({number(argv[1], 65536), number(argv[2], 262144), number(argv[3], 65536)});
        } else {
            shapes = {{{1, 1, 1}}, {{2, 3, 2}}, {{1, 128, 256}}, {{7, 137, 263}}, {{33, 129, 513}}, {{32, 256, 1024}}};
        }
        const rk3588::npu::Device device;
        const auto & info = device.info();
        std::cout << "{\"device\":\"" << info.path << "\",\"driver_version\":" << info.driver_version
                  << ",\"hardware_version\":" << info.hardware_version << ",\"iommu\":" << (info.iommu ? "true" : "false")
                  << "}" << std::endl;
        if (argc == 2) {
            return 0;
        }
        for (const auto & shape : shapes) {
            if (integer) run_int8_case(device, shape[0], shape[1], shape[2], iterations, core_mask);
            else run_case(device, shape[0], shape[1], shape[2], iterations, core_mask);
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "probe_rknpu: " << error.what() << '\n';
        return 1;
    }
}
