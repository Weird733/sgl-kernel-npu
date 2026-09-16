"""基于 tms test/cuda_graph.py 结构复现 aclrtMallocPhysical ret=507899.

对标生产 (qwen35-9B-mtp-4xnpu colocate):
  - KV cache 生产规模 (~26GB) 的 region 分配, 占满驱动 huge-page 池
  - capture_one: 2x warmup (多轮大中间张量 churn + aicpu Fill), 每个 warmup 前 sync
  - warmup 后无 sync, 经 empty_cache() 把物理内存归还驱动 (async return window)
  - 直接进入 torch_memory_saver.cuda_graph 捕获, 捕获内第一个分配 -> 507899

复现变量 (env):
  KV_REGION_GB       KV region 大小, 默认 26 (生产 0.6 * 64GB)
  WARMUP_LOOPS       每次 warmup 的 churn 轮数, 默认 48 (对标层数)
  WARMUP_SIZE_GB     每轮中间张量大小, 默认 1
  EMPTY_CACHE        0/1 warmup 后 empty_cache 打开窗口, 默认 1
  SYNC_BEFORE_CAPTURE 0/1 warmup 与捕获之间 sync (验证修复), 默认 0
  N_CAPTURES         捕获几个 shape, 默认 10 (生产 bs 列表)
用法:
  LD_PRELOAD=.../torch_memory_saver_hook_mode_preload.abi3.so TMS_HOOK_MODE=preload \
  ASCEND_RT_VISIBLE_DEVICES=1 python repro_507899_v2.py
"""
import logging
import os
import sys
import time

import torch
from torch_memory_saver import torch_memory_saver

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

KV_REGION_GB = int(os.environ.get("KV_REGION_GB", "26"))
WARMUP_LOOPS = int(os.environ.get("WARMUP_LOOPS", "48"))
WARMUP_SIZE_GB = float(os.environ.get("WARMUP_SIZE_GB", "1"))
EMPTY_CACHE = os.environ.get("EMPTY_CACHE", "1") == "1"
SYNC_BEFORE_CAPTURE = os.environ.get("SYNC_BEFORE_CAPTURE", "0") == "1"
N_CAPTURES = int(os.environ.get("N_CAPTURES", "10"))


def gb(n):
    return int(n * 1024**3)


class KVCache:
    """对标 sglang memory_pool region tag=kv_cache"""

    def __init__(self, size_gb):
        with torch_memory_saver.region(tag="kv_cache"):
            self.kv_buffer = torch.full(
                (gb(size_gb) // 2,), 1, dtype=torch.bfloat16, device="npu"
            )
        print(f"[repro] kv_cache {size_gb}GB ptr={hex(self.kv_buffer.data_ptr())}", flush=True)

    def execute(self, arg: torch.Tensor, loops: int, size_gb: float) -> torch.Tensor:
        """对标模型前向: 多轮 aicpu Fill + 大中间张量, 随作用域释放"""
        ans = (arg + self.kv_buffer.mean(dim=0)).mean()
        for _ in range(loops):
            x = torch.full(
                (int(gb(size_gb) // 2),), 1, dtype=torch.bfloat16, device="npu"
            )
            ans = (x * 2 + ans).mean()
        return ans


def capture_one(fn, tag):
    """对标 NPUCudaGraphBackend.capture_one: 2x warmup (每轮前 sync) + 捕获"""
    stream = torch.npu.Stream()
    for _ in range(2):
        torch.npu.synchronize()
        fn()
    torch.npu.synchronize() if SYNC_BEFORE_CAPTURE else None

    if EMPTY_CACHE:
        torch.npu.empty_cache()  # 物理内存归还驱动, 打开 async-return 窗口
        print("[repro] empty_cache() done (物理归还驱动)", flush=True)

    g = torch.npu.NPUGraph()
    pool = torch.npu.graph_pool_handle()
    with torch_memory_saver.cuda_graph(g, tag=tag, pool=pool, stream=stream):
        out = fn()
    return g, out


def run():
    cache = KVCache(KV_REGION_GB)
    static_input = torch.zeros((5,), dtype=torch.float32, device="npu")

    def fn():
        return cache.execute(static_input, WARMUP_LOOPS, WARMUP_SIZE_GB)

    print(f"[repro] kv={KV_REGION_GB}GB loops={WARMUP_LOOPS} warmup_size={WARMUP_SIZE_GB}GB "
          f"empty_cache={EMPTY_CACHE} sync={SYNC_BEFORE_CAPTURE}", flush=True)
    for i in range(N_CAPTURES):
        print(f"[repro] capture #{i} ...", flush=True)
        g, out = capture_one(fn, tag="graph")
        print(f"[repro] capture #{i} OK out={out}", flush=True)

    print("[repro] NO CRASH -- 本次未复现 507899", flush=True)


if __name__ == "__main__":
    run()
