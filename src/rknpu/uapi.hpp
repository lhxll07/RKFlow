#pragma once

#include <cstddef>
#include <cstdint>
#include <sys/ioctl.h>

namespace rk3588::npu::abi {

struct DrmVersion {
    int major, minor, patch;
    size_t name_len;
    char * name;
    size_t date_len;
    char * date;
    size_t desc_len;
    char * desc;
};

struct Action {
    uint32_t flags, value;
};

struct MemCreate {
    uint32_t handle, flags;
    uint64_t size, obj_addr, dma_addr, sram_size;
    int32_t iommu_domain_id;
    uint32_t core_mask;
};

struct MemMap {
    uint32_t handle, reserved;
    uint64_t offset;
};

struct MemDestroy {
    uint32_t handle, reserved;
    uint64_t obj_addr;
};

struct MemSync {
    uint32_t flags, reserved;
    uint64_t obj_addr, offset, size;
};

struct Task {
    uint32_t flags, op_idx, enable_mask, int_mask, int_clear, int_status;
    uint32_t regcfg_amount, regcfg_offset;
    uint64_t regcmd_addr;
} __attribute__((packed));

struct SubcoreTask {
    uint32_t task_start, task_number;
};

struct Submit {
    uint32_t flags, timeout, task_start, task_number, task_counter;
    int32_t priority;
    uint64_t task_obj_addr;
    uint32_t iommu_domain_id, reserved;
    uint64_t task_base_addr;
    int64_t hw_elapse_time;
    uint32_t core_mask;
    int32_t fence_fd;
    SubcoreTask subcore_task[5];
};

static_assert(sizeof(void *) == 8 && sizeof(DrmVersion) == 64);
static_assert(sizeof(Action) == 8 && sizeof(MemCreate) == 48);
static_assert(sizeof(MemMap) == 16 && sizeof(MemDestroy) == 16);
static_assert(sizeof(MemSync) == 32);
static_assert(sizeof(Task) == 40 && sizeof(Submit) == 104);
static_assert(offsetof(Submit, task_obj_addr) == 24);
static_assert(offsetof(Submit, subcore_task) == 64);

constexpr unsigned long drm_version = _IOWR('d', 0x00, DrmVersion);
constexpr unsigned long action = _IOWR('d', 0x40, Action);
constexpr unsigned long submit = _IOWR('d', 0x41, Submit);
constexpr unsigned long mem_create = _IOWR('d', 0x42, MemCreate);
constexpr unsigned long mem_map = _IOWR('d', 0x43, MemMap);
constexpr unsigned long mem_destroy = _IOWR('d', 0x44, MemDestroy);
constexpr unsigned long mem_sync = _IOWR('d', 0x45, MemSync);

}
