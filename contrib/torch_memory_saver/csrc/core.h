#pragma once
#include "utils.h"
#include <atomic>
#include <mutex>
#include <stdio.h>
#include <string>
#include <sys/types.h>
#include <unordered_map>

enum class AllocationState {
  // Memory is mapped and accessible
  ACTIVE,
  // Memory is unmapped and inaccessible
  PAUSED
};

struct AllocationMetadata {
  size_t size;
  int device;
  aclrtDrvMemHandle allocHandle;
  std::string tag;
  AllocationState state;
  bool enable_cpu_backup;
  void *cpu_backup;
};

class TorchMemorySaver {
public:
  static TorchMemorySaver &instance();

  aclError malloc(void **ptr, int device, size_t size, const std::string &tag,
                  bool enable_cpu_backup);
  aclError free(void *ptr);

  void pause(const std::string &tag);
  void resume(const std::string &tag);
  void set_memory_margin_bytes(uint64_t value) {
    memory_margin_bytes_.store(value);
  }
  uint8_t *get_cpu_backup_pointer(const uint8_t *query_gpu_ptr,
                                  uint64_t query_size);

private:
  TorchMemorySaver();
  ~TorchMemorySaver() = default;
  TorchMemorySaver(const TorchMemorySaver &) = delete;
  TorchMemorySaver &operator=(const TorchMemorySaver &) = delete;

  std::mutex allocator_metadata_mutex_;
  std::unordered_map<void *, AllocationMetadata> allocation_metadata_;
  std::atomic<uint64_t> memory_margin_bytes_ = 0;
};
