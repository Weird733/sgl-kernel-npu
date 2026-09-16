"""v4: 捕获内部 TMS alloc/free 轮转复现 aclrtMallocPhysical ret=507899.

推导: 生产的 32B 分配失败发生在捕获进行中 -> 捕获 forward 内部先有
TMS free (中间张量作用域结束, aclrtFreePhysical), 且 warmup/前向的
aicpu 内核仍在飞 (driver 级 sync 不覆盖 aicpu, entrypoint.py:66),
下一次 TMS::malloc 撞上损坏的驱动状态 (core.cpp:88-93 注释).

序列 (全部在 cuda_graph 捕获内):
  warmup x2 (对标 capture_one, 每轮前 sync, 轮后不 sync)
  -> 捕获: alloc big (TMS) -> aicpu Fill 写它 -> del big (TMS::free)
           -> alloc small (TMS)  <- 期望 507899

用法:
  LD_PRELOAD=.../torch_memory_saver_hook_mode_preload.abi3.so TMS_HOOK_MODE=preload \
  ASCEND_RT_VISIBLE_DEVICES=1 python repro_507899_v4.py
"""
import os
import sys

import torch
from torch_memory_saver import torch_memory_saver

KV_GB = float(os.environ.get("KV_GB", "26"))     # KV region, 生产 0.6*64GB
BIG_GB = float(os.environ.get("BIG_GB", "1"))    # 捕获内轮转的中间张量
ROUNDS = int(os.environ.get("ROUNDS", "4"))      # 捕获内轮转次数


def gb(n):
    return int(n * 1024**3)


def main():
    print(f"[repro] KV_GB={KV_GB} BIG_GB={BIG_GB} ROUNDS={ROUNDS}", flush=True)

    with torch_memory_saver.region(tag="kv_cache"):
        kv = torch.full((gb(KV_GB) // 2,), 1, dtype=torch.bfloat16, device="npu")
    print(f"[repro] kv_cache {KV_GB}GB OK", flush=True)

    def warmup_fn():
        x = torch.full((gb(1) // 2,), 1, dtype=torch.bfloat16, device="npu")
        return (x + kv.mean(dim=0)).mean()

    def capture_fn():
        # 对标 MTP verify 前向: 中间张量轮转 (alloc -> aicpu 写 -> free -> 再 alloc)
        for i in range(ROUNDS):
            big = torch.full((gb(BIG_GB) // 2,), 1, dtype=torch.bfloat16, device="npu")
            big2 = torch.full_like(big, 2)   # aicpu Fill 写 big 内存
            del big2
            del big                          # TMS::free 在捕获中, aicpu 仍在飞
            small = torch.zeros(8, dtype=torch.float32, device="npu")  # 期望 507899
        return small

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(2):
            torch.npu.synchronize()
            warmup_fn()
        print("[repro] warmup x2 done (无 sync 直接进捕获)", flush=True)

        g = torch.npu.NPUGraph()
        pool = torch.npu.graph_pool_handle()
        print("[repro] entering capture ...", flush=True)
        with torch_memory_saver.cuda_graph(g, tag="graph", pool=pool, stream=stream):
            out = capture_fn()

    print("[repro] NO CRASH -- 本次未复现", flush=True)


if __name__ == "__main__":
    main()
