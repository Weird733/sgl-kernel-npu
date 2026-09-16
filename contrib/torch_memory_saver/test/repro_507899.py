"""复现 sglang verify NPU graph 捕获期的 aclrtMallocPhysical ret=507899 崩溃.

对标真实崩溃序列 (qwen35-9B-mtp-4xnpu colocate, 2026-08-12):
  NPUCudaGraphBackend.capture_one (sglang .../npu_cudagraph_backend.py:107)
    1. 2x warmup forward: 大中间张量分配/释放 + aicpu 内核 (Fill), 每个 warmup 前 sync
    2. warmup 结束后无 sync, 直接进入 torch.npu.graph 捕获 (TMS region tag="graph")
    3. 捕获 forward 的第一个分配 -> TorchMemorySaver::malloc(retry=false)
       -> aclrtMallocPhysical -> 507899 (ACL_ERROR_RT_DRV_INTERNAL_ERROR) -> exit(1)

复现变量 (env):
  REPRO_SYNC_BEFORE_CAPTURE=1  在 warmup 与捕获之间加 torch.npu.synchronize() (验证修复方向)
  REPRO_EMPTY_CACHE=0          不显式 empty_cache (靠 warmup 分配器行为打开窗口)
用法:
  LD_PRELOAD=.../torch_memory_saver_hook_mode_preload.abi3.so TMS_HOOK_MODE=preload \
  ASCEND_RT_VISIBLE_DEVICES=1 python repro_507899.py
"""
import os
import sys
import time

import torch
import torch_npu  # noqa: F401
from torch_memory_saver import torch_memory_saver


def gb(n):
    return int(n * 1024**3)


KV_SIZE = gb(6)          # 对标 KV cache region (memory_pool.py)
WARMUP_SIZE = gb(4)      # 对标 warmup 前向中间张量
CAPTURE_SIZE = gb(2)     # 捕获内大张量

SYNC_BEFORE_CAPTURE = os.environ.get("REPRO_SYNC_BEFORE_CAPTURE", "0") == "1"
EMPTY_CACHE = os.environ.get("REPRO_EMPTY_CACHE", "1") == "1"

print(
    f"[repro] sync_before_capture={SYNC_BEFORE_CAPTURE} empty_cache={EMPTY_CACHE}",
    flush=True,
)

# --- 阶段 1: KV cache region (对标 sglang memory_pool region tag=kv_cache) ---
with torch_memory_saver.region(tag="kv_cache"):
    kv = torch.full((KV_SIZE // 2,), 1, dtype=torch.bfloat16, device="npu")  # aicpu Fill
print(f"[repro] kv_cache allocated {KV_SIZE / 2**30:.1f} GB ptr={hex(kv.data_ptr())}", flush=True)


def forward_fn():
    """对标模型前向: aicpu Fill + 大中间张量 + reduce (张量随作用域释放)"""
    x = torch.full((WARMUP_SIZE // 2,), 1, dtype=torch.bfloat16, device="npu")
    y = (x * 2 + kv.mean(dim=0)).mean()
    return y


# --- 阶段 2: warmup + 捕获 (对标 capture_one) ---
stream = torch.npu.Stream()
with torch.npu.stream(stream):
    for i in range(2):
        torch.npu.synchronize()
        forward_fn()
        print(f"[repro] warmup #{i} done", flush=True)

    if EMPTY_CACHE:
        torch.npu.empty_cache()
        print("[repro] empty_cache() done (物理内存归还驱动, async return window)", flush=True)

    if not SYNC_BEFORE_CAPTURE:
        # 对标生产: warmup 后无 sync, aicpu 内核可能仍在飞
        print("[repro] no sync before capture (aicpu may still be in flight)", flush=True)
    else:
        torch.npu.synchronize()
        print("[repro] torch.npu.synchronize() before capture", flush=True)

    pool = torch.npu.graph_pool_handle()
    g = torch.npu.NPUGraph()
    print("[repro] entering torch.npu.graph capture ...", flush=True)
    with torch_memory_saver.cuda_graph(g, tag="graph", pool=pool, stream=stream):
        # 捕获内第一个分配, 对标生产里的 32B 小分配
        small = torch.zeros(1, dtype=torch.float32, device="npu")
        out = forward_fn()

print("[repro] NO CRASH -- 本次未复现 507899", flush=True)
print(f"[repro] small={small} out={out}", flush=True)
