#pragma once

#include "ggml-backend.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct rk3588_npu_stats {
    uint64_t submissions;
    uint64_t tasks;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t resident_bytes;
    uint64_t quantized_submissions;
};

struct rk3588_npu_profile {
    uint64_t weight_uploads;
    uint64_t weight_reuses;
    uint64_t plan_create_ns;
    uint64_t weight_convert_ns;
    uint64_t weight_pack_ns;
    uint64_t buffer_alloc_ns;
    uint64_t command_build_ns;
    uint64_t input_convert_ns;
    uint64_t input_pack_ns;
    uint64_t submit_wait_ns;
    uint64_t hardware_ns;
    uint64_t output_merge_ns;
};

typedef struct rk3588_npu_stats (*rk3588_npu_get_stats_fn)(ggml_backend_t backend);
typedef struct rk3588_npu_stats (*rk3588_npu_global_stats_fn)(void);
typedef struct rk3588_npu_profile (*rk3588_npu_get_profile_fn)(ggml_backend_t backend);
typedef struct rk3588_npu_profile (*rk3588_npu_global_profile_fn)(void);

#ifdef __cplusplus
}
#endif
