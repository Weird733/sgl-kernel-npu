#include "core.h"
#include "api_forwarder.h"
#include "utils.h"

#include <pthread.h>

TorchMemorySaver::TorchMemorySaver() {}

TorchMemorySaver &TorchMemorySaver::instance() {
  static TorchMemorySaver instance;
  return instance;
}

aclError TorchMemorySaver::malloc(void **ptr, int device, size_t size,
                                  const std::string &tag,
                                  const bool enable_cpu_backup) {
  const uint64_t memory_margin_bytes = memory_margin_bytes_.load();
  if (memory_margin_bytes > 0) {
    size_t free_bytes, total_bytes;
    ACL_ERROR_CHECK(aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes));
    if (memory_margin_bytes + size > free_bytes) {
      std::cout << "[torch_memory_saver.cpp] TorchMemorySaver::malloc return OOM since"
                << " memory_margin_bytes=" << memory_margin_bytes
                << " size=" << size
                << " free_bytes=" << free_bytes
                << std::endl;
      return ACL_ERROR_RT_MEMORY_ALLOCATION;
    }
  }

  aclrtDrvMemHandle allocHandle;
  CANNUtils::cann_mem_create(&allocHandle, size, device, /*retry=*/false);
  int ret = aclrtReserveMemAddress(ptr, size, 0, nullptr, 0);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtReserveMemAddress failed");
  ret = aclrtMapMem(*ptr, size, 0, allocHandle, 0);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMapMem failed");
  {
    const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
    allocation_metadata_.emplace(
        *ptr, AllocationMetadata{size, device, allocHandle, tag,
                                 AllocationState::ACTIVE, enable_cpu_backup,
                                 nullptr});
  }
#ifdef TMS_DEBUG_LOG
  std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.cuda_malloc "
            << " ptr=" << ptr << " *ptr=" << *ptr << " size=" << size
            << " allocHandle=" << allocHandle << " tag=" << tag
            << " tid=" << (unsigned long)pthread_self() << std::endl;
#endif
  return ACL_SUCCESS;
}

aclError TorchMemorySaver::free(void *ptr) {
  AllocationMetadata metadata;
  {
    const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
    if (allocation_metadata_.count(ptr) == 0) {
      return APIForwarder::call_real_aclrt_free(ptr);
    }
    metadata = allocation_metadata_[ptr];
    allocation_metadata_.erase(ptr);
  }

  static constexpr int32_t kSyncTimeoutMs = 3000;
  int ret = aclrtSynchronizeDeviceWithTimeout(kSyncTimeoutMs);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtSynchronizeDeviceWithTimeout failed.");
  if (AllocationState::ACTIVE == metadata.state) {
    ret = aclrtUnmapMem(ptr);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtUnmapMem failed.");
    ret = aclrtFreePhysical(metadata.allocHandle);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreePhysical failed.");
  }
  ret = aclrtReleaseMemAddress(ptr);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtReleaseMemAddress failed.");

  if (nullptr != metadata.cpu_backup) {
    ret = aclrtFreeHost(metadata.cpu_backup);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreeHost failed.");
    metadata.cpu_backup = nullptr;
  }

#ifdef TMS_DEBUG_LOG
  std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.cuda_free "
            << " ptr=" << ptr << " metadata.size=" << metadata.size
            << " metadata.allocHandle=" << metadata.allocHandle
            << " tag=" << metadata.tag
            << " tid=" << (unsigned long)pthread_self() << std::endl;
#endif
  return ACL_SUCCESS;
}

void TorchMemorySaver::pause(const std::string &tag) {
  const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
  // Ensure all kernels touching the physical memory have finished before
  // unmapping/freeing it; otherwise the driver may hit an internal error
  // (e.g. aclrtMallocPhysical ret=507899 / aicpu exception) on the next alloc.
  static constexpr int32_t kSyncTimeoutMs = 3000;
  int ret = aclrtSynchronizeDeviceWithTimeout(kSyncTimeoutMs);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtSynchronizeDeviceWithTimeout failed.");
  for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end();
       ++it) {
    void *ptr = it->first;
    AllocationMetadata &metadata = it->second;
    if (!tag.empty() && metadata.tag != tag) {
      continue;
    }

    if (metadata.state != AllocationState::ACTIVE) {
      std::cerr << "[torch_memory_saver.cpp] Cannot pause allocation that is not active."
                << " tag=" << metadata.tag << " ptr=" << std::to_string((uintptr_t)ptr)
                << " file=" << __FILE__ << " func=" << __func__ << " line=" << __LINE__
                << std::endl;
      exit(1);
    }

    if (metadata.enable_cpu_backup) {
      if (nullptr == metadata.cpu_backup) {
        aclrtMallocHost(&metadata.cpu_backup, metadata.size);
      }
      SIMPLE_CHECK(metadata.cpu_backup != nullptr,
                   "cpu_backup should not be nullptr");
      aclrtMemcpy(metadata.cpu_backup, metadata.size, ptr, metadata.size,
                  ACL_MEMCPY_DEVICE_TO_HOST);
    }

    int ret = aclrtUnmapMem(ptr);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtUnmapMem failed.");
    ret = aclrtFreePhysical(metadata.allocHandle);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreePhysical failed.");

    metadata.state = AllocationState::PAUSED;

#ifdef TMS_DEBUG_LOG
    std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.pause"
              << " ptr=" << ptr << " metadata.size=" << metadata.size
              << " metadata.allocHandle=" << metadata.allocHandle
              << " tag=" << metadata.tag << " filter_tag=" << tag
              << " metadata.enable_cpu_backup=" << metadata.enable_cpu_backup
              << " tid=" << (unsigned long)pthread_self() << std::endl;

#endif
  }
}

void TorchMemorySaver::resume(const std::string &tag) {
  const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);

  for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end();
       ++it) {
    void *ptr = it->first;
    AllocationMetadata &metadata = it->second;

    if (!tag.empty() && metadata.tag != tag) {
      continue;
    }

    if (metadata.state != AllocationState::PAUSED) {
      std::cerr << "[torch_memory_saver.cpp] Cannot resume allocation that is not paused."
                << " tag=" << metadata.tag << " ptr=" << std::to_string((uintptr_t)ptr)
                << " file=" << __FILE__ << " func=" << __func__ << " line=" << __LINE__
                << std::endl;
      exit(1);
    }

    aclrtDrvMemHandle newAllocHandle;
    CANNUtils::cann_mem_create(&newAllocHandle, metadata.size, metadata.device,
                               /*retry=*/true);

    aclrtMapMem(ptr, metadata.size, 0, newAllocHandle, 0);

    if (metadata.enable_cpu_backup) {
      SIMPLE_CHECK(metadata.cpu_backup != nullptr,
                   "cpu_backup should not be nullptr");
      // TODO may use cudaMemcpyAsync if needed
      aclrtMemcpy(ptr, metadata.size, metadata.cpu_backup, metadata.size,
                  ACL_MEMCPY_HOST_TO_DEVICE);
      aclrtFreeHost(metadata.cpu_backup);
      metadata.cpu_backup = nullptr;
    }

#ifdef TMS_DEBUG_LOG
    std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.resume"
              << " ptr=" << ptr << " metadata.size=" << metadata.size
              << " (old)metadata.allocHandle=" << metadata.allocHandle
              << " (new)newAllocHandle=" << newAllocHandle
              << " tag=" << metadata.tag << " filter_tag=" << tag
              << " metadata.enable_cpu_backup=" << metadata.enable_cpu_backup
              << " tid=" << (unsigned long)pthread_self() << std::endl;
#endif

    metadata.state = AllocationState::ACTIVE;
    metadata.allocHandle = newAllocHandle;
  }
}

uint8_t *TorchMemorySaver::get_cpu_backup_pointer(const uint8_t *query_gpu_ptr,
                                                  uint64_t query_size) {
  const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);

  for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end();
       ++it) {
    uint8_t *ptr = (uint8_t *)it->first;
    AllocationMetadata &metadata = it->second;

    size_t total_size = metadata.size;

    if ((ptr <= query_gpu_ptr) && (query_gpu_ptr + query_size <= ptr + total_size)) {
      const size_t offset = query_gpu_ptr - ptr;
      if (metadata.state == AllocationState::ACTIVE) {
        return nullptr;
      } else {
        SIMPLE_CHECK(nullptr != metadata.cpu_backup,
            "get_cpu_backup_pointer: found paused allocation but cpu_backup does not exist, do you forget to enable cpu backup");
        return (uint8_t *)metadata.cpu_backup + offset;
      }
    }
  }

  std::cerr << "[torch_memory_saver.cpp] get_cpu_backup_pointer fail to find backup "
            << " query_gpu_ptr=" << query_gpu_ptr << " query_size=" << query_size
            << std::endl;
  exit(1);
}
