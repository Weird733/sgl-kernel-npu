#pragma once
#include <acl/acl.h>
#include <iostream>
#include <unistd.h>

// Cannot use pytorch (libc10.so) since LD_PRELOAD happens earlier than `import
// torch` Thus copy from torch Macros.h
#if defined(__GNUC__) || defined(__ICL) || defined(__clang__)
#define C10_LIKELY(expr) (__builtin_expect(static_cast<bool>(expr), 1))
#define C10_UNLIKELY(expr) (__builtin_expect(static_cast<bool>(expr), 0))
#else
#define C10_LIKELY(expr) (expr)
#define C10_UNLIKELY(expr) (expr)
#endif

#define SIMPLE_CHECK(COND, MSG)                                                \
  do {                                                                         \
    if (!(COND)) {                                                             \
      std::cerr << "[torch_memory_saver.cpp] " << MSG << " file=" << __FILE__  \
                << " func=" << __func__ << " line=" << __LINE__ << std::endl;  \
      exit(1);                                                                 \
    }                                                                          \
  } while (false)

#define ACL_ERROR_CHECK(EXPR)                                                  \
  do {                                                                         \
    aclError __result = (EXPR);                                                \
    if (__result != ACL_SUCCESS) {                                             \
      std::cerr << "[torch_memory_saver.cpp] aclError error: "                \
                << __result << " file=" << __FILE__ << " func=" << __func__   \
                << " line=" << __LINE__ << std::endl;                          \
      exit(1);                                                                 \
    }                                                                          \
  } while (false)

namespace CANNUtils {
// On Ascend, physical memory just freed by aclrtFreePhysical may not be
// immediately reusable by the driver (async return window), making a
// re-allocation fail with 507899 (ACL_ERROR_RT_DRV_INTERNAL_ERROR,
// drvRetCode=42). Recovery can take seconds; retry over a long window.
// This only affects resume() (retry=true); fresh allocations (retry=false)
// fail fast so a real OOM (207001) is reported immediately.
static void cann_mem_create(aclrtDrvMemHandle *alloc_handle, size_t size,
                            int device, bool retry) {
  aclrtPhysicalMemProp prop = {};
  prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  prop.memAttr = ACL_HBM_MEM_HUGE;
  prop.reserve = 0;
  prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
  aclError ret = aclrtMallocPhysical(alloc_handle, size, &prop, 0);
  if (ret != ACL_SUCCESS && retry) {
    for (int i = 0; i < 300 && ret != ACL_SUCCESS; ++i) {
      usleep(100000);
      ret = aclrtMallocPhysical(alloc_handle, size, &prop, 0);
    }
  }
  if (ret != ACL_SUCCESS) {
    size_t free_bytes = 0, total_bytes = 0;
    aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes);
    std::cerr << "[torch_memory_saver.cpp] aclrtMallocPhysical failed ret="
              << ret << " size=" << size << " device=" << device
              << " free=" << free_bytes << " total=" << total_bytes
              << " file=" << __FILE__ << " func=" << __func__ << " line=" << __LINE__
              << std::endl;
    exit(1);
  }
}

static int cann_ctx_get_device() {
  int ans;
  aclError ret = aclrtGetDevice(&ans);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtGetDevice failed");
  return ans;
}

static int cann_device_get(int device_ordinal) { return device_ordinal; }

} // namespace CANNUtils

inline bool get_bool_env_var(const char *name) {
  const char *env_cstr = std::getenv(name);
  if (env_cstr == nullptr) {
    return false;
  }

  std::string env_str(env_cstr);
  if (env_str == "1" || env_str == "true" || env_str == "TRUE" ||
      env_str == "yes" || env_str == "YES") {
    return true;
  }
  if (env_str == "0" || env_str == "false" || env_str == "FALSE" ||
      env_str == "no" || env_str == "NO") {
    return false;
  }

  std::cerr
      << "[torch_memory_saver.cpp] Unsupported environment variable value "
      << " name=" << name << " value=" << env_str << std::endl;
  return false;
}
