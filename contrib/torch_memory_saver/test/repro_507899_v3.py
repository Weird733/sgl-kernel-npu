"""v3: 按 core.cpp pause() 注释的触发条件复现 aclrtMallocPhysical ret=507899.

关键机制 (core.cpp:88-93 注释):
  "Ensure all kernels touching the physical memory have finished before
   unmapping/freeing it; otherwise the driver may hit an internal error
   (e.g. aclrtMallocPhysical ret=507899 / aicpu exception) on the next alloc."

生产场景: warmup 前向 (MTP verify, GDN/aicpu 内核) 运行期间, TMS 管理的
中间缓存 (mamba intermediate cache / KV 池) 被释放再分配:
  - TMS::free 只做 driver 级 aclrtSynchronizeDevice, 不覆盖 aicpu 内核
    (entrypoint.py:66 注释)
  - aicpu 内核还在写被释放的物理内存 -> 驱动内部状态损坏
  - 下一次 TMS::malloc -> aclrtMallocPhysical -> 507899 -> exit(1)

复现: region 张量上启动大 aicpu Fill, 未完成时 del (TMS::free), 立即再分配.
用法:
  LD_PRELOAD=.../torch_memory_saver_hook_mode_preload.abi3.so TMS_HOOK_MODE=preload \
  ASCEND_RT_VISIBLE_DEVICES=1 python repro_507899_v3.py
"""
import os
import sys
import time

import torch
from torch_memory_saver import torch_memory_saver

BUF_GB = float(os.environ.get("BUF_GB", "2"))      # 每块 region 缓存大小
ROUNDS = int(os.environ.get("ROUNDS", "5"))        # 轮数
CAPTURE = os.environ.get("CAPTURE", "1") == "1"    # 是否进入 cuda_graph 捕获


def gb(n):
    return int(n * 1024**3)


def main():
    print(f"[repro] BUF_GB={BUF_GB} ROUNDS={ROUNDS} CAPTURE={CAPTURE}", flush=True)

    # 对标 mamba intermediate cache: region 内缓存轮转 (free + 重新分配)
    for i in range(ROUNDS):
        with torch_memory_saver.region(tag="mamba_cache"):
            buf = torch.full((gb(BUF_GB) // 2,), 1, dtype=torch.bfloat16, device="npu")
            # 在 buf 上启动大 aicpu Fill, 不等待 -> 内核仍在飞时释放
            buf2 = torch.full_like(buf, 2)   # aicpu 内核写入 buf 内存
            del buf2
            del buf                          # TMS::free: driver sync 不覆盖 aicpu
        # 紧接的 TMS 分配: 期望撞上 507899
        with torch_memory_saver.region(tag="graph"):
            small = torch.zeros(8, dtype=torch.float32, device="npu")
        print(f"[repro] round #{i} OK", flush=True)

    if CAPTURE:
        stream = torch.npu.Stream()
        g = torch.npu.NPUGraph()
        pool = torch.npu.graph_pool_handle()
        with torch.npu.stream(stream):
            with torch_memory_saver.cuda_graph(g, tag="graph", pool=pool, stream=stream):
                out = torch.zeros(8, dtype=torch.float32, device="npu") + 1

    print("[repro] NO CRASH -- 本次未复现", flush=True)


if __name__ == "__main__":
    main()
