import ctypes
import logging
import os
from contextlib import contextmanager
from typing import Optional

import numpy as np
import torch
import torch_npu

from .binary_wrapper import BinaryWrapper
from .hooks.base import HookMode, HookUtilBase

logger = logging.getLogger(__name__)

_TAG_DEFAULT = "default"


class TorchMemorySaver:
    def __init__(self):
        self._impl_ctor_kwargs = {}
        self._impl: Optional[_TorchMemorySaverImpl] = None

    @contextmanager
    def region(self, tag: str = _TAG_DEFAULT, enable_cpu_backup: bool = False):
        """Context manager for memory saving with optional tag"""
        self._ensure_initialized()
        with self._impl.region(tag=tag, enable_cpu_backup=enable_cpu_backup):
            yield

    @contextmanager
    def cuda_graph(
        self,
        cuda_graph,
        pool=None,
        stream=None,
        capture_error_mode="global",
        tag: str = _TAG_DEFAULT,
        enable_cpu_backup: bool = False,
    ):
        """Similar to `torch.cuda.graph`, but ensures memory in it to be pauseable."""
        self._ensure_initialized()
        with self._impl.cuda_graph(
            cuda_graph=cuda_graph,
            pool=pool,
            stream=stream,
            capture_error_mode=capture_error_mode,
            tag=tag,
            enable_cpu_backup=enable_cpu_backup,
        ):
            yield

    @contextmanager
    def disable(self):
        self._ensure_initialized()
        with self._impl.disable():
            yield

    def pause(self, tag: Optional[str] = None):
        """Pause memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        # Ensure all async torch_npu ops (e.g. aicpu kernels such as Fill) have
        # finished before the C++ side unmaps/frees the physical memory; the
        # driver-side aclrtSynchronizeDevice in C++ does not cover them and an
        # in-flight kernel would touch freed memory (aicpu exception 507018).
        torch.npu.synchronize()
        self._impl.pause(tag=tag)

    def resume(self, tag: Optional[str] = None):
        """Resume memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.resume(tag=tag)

    # for compatibility
    @property
    def memory_margin_bytes(self):
        raise NotImplementedError("Only setter is supported")

    @memory_margin_bytes.setter
    def memory_margin_bytes(self, value: int):
        self._ensure_initialized()
        self._impl._binary_wrapper.cdll.set_memory_margin_bytes(value)

    def get_cpu_backup(self, x: torch.Tensor, zero_copy: bool = False):
        self._ensure_initialized()
        return self._impl.get_cpu_backup(x, zero_copy=zero_copy)

    # for compatibility
    @property
    def enabled(self):
        return True

    @property
    def hook_mode(self):
        raise AttributeError

    @hook_mode.setter
    def hook_mode(self, hook_mode: HookMode):
        assert (
            self._impl_ctor_kwargs is not None
        ), "Cannot configure after initialization"
        self._impl_ctor_kwargs["hook_mode"] = hook_mode

    def _ensure_initialized(self):
        if self._impl is not None:
            return
        self._impl = _TorchMemorySaverImpl(**self._impl_ctor_kwargs)
        del self._impl_ctor_kwargs


class _TorchMemorySaverImpl:
    def __init__(self, hook_mode: HookMode = None):
        if hook_mode is None:
            hook_mode = os.environ.get("TMS_HOOK_MODE", "torch")
        self._hook_mode = hook_mode
        self._hook_util = HookUtilBase.create(hook_mode=hook_mode)
        self._binary_wrapper = BinaryWrapper(
            path_binary=self._hook_util.get_path_binary()
        )
        self._mem_pool = torch.npu.MemPool(allocator=self._hook_util.get_allocator())
        _sanity_checks()

    @contextmanager
    def region(self, tag: str, enable_cpu_backup: bool):
        with torch.npu.use_mem_pool(self._mem_pool):
            with self._with_region_config(tag=tag, enable_cpu_backup=enable_cpu_backup):
                yield

    @contextmanager
    def cuda_graph(
        self,
        cuda_graph,
        pool,
        stream,
        capture_error_mode,
        tag: str,
        enable_cpu_backup: bool,
    ):
        assert (
            self._hook_mode == "preload"
        ), "Only hook_mode=preload supports pauseable CUDA Graph currently"
        with torch.npu.graph(
            cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode
        ):
            with self._with_region_config(tag=tag, enable_cpu_backup=enable_cpu_backup):
                yield

    @contextmanager
    def _with_region_config(self, tag: str, enable_cpu_backup: bool):
        cdll = self._binary_wrapper.cdll
        orig_tag = cdll.tms_get_current_tag().decode("utf-8")
        orig_interesting_region = cdll.tms_get_interesting_region()
        orig_enable_cpu_backup = cdll.tms_get_enable_cpu_backup()

        self._binary_wrapper.set_config(
            tag=tag, interesting_region=True, enable_cpu_backup=enable_cpu_backup
        )
        try:
            yield
        finally:
            assert cdll.tms_get_interesting_region()
            assert cdll.tms_get_enable_cpu_backup() == enable_cpu_backup
            assert cdll.tms_get_current_tag().decode("utf-8") == tag
            self._binary_wrapper.set_config(
                tag=orig_tag,
                interesting_region=orig_interesting_region,
                enable_cpu_backup=orig_enable_cpu_backup,
            )

    @contextmanager
    def disable(self, dispose_mem_pool_after_use: bool = True):
        if not dispose_mem_pool_after_use:
            raise ValueError("Only dispose_mem_pool_after_use=True is supported now")
        if not self._binary_wrapper.cdll.tms_get_interesting_region():
            raise RuntimeError("disable() should be called only when tms is active")

        self._binary_wrapper.cdll.tms_set_interesting_region(False)
        try:
            # Affected by the memory allocation mechanism of torch_npu, a new mempool must be adopted.
            # Otherwise, paused virtual addresses may be reused, causing memory conflicts and trigger errors.
            pool = torch.npu.MemPool()
            with torch.npu.use_mem_pool(pool):
                yield

            torch.npu.synchronize()
            # Note that this operation does not release the device memory
            # immediately: _npu_releasePool only returns blocks to the caching
            # allocator; the physical memory is returned to the driver by the
            # empty_cache() call in the finally block below.
            torch_npu._C._npu_releasePool(torch.npu.current_device(), pool.id)
            del pool
        finally:
            self._binary_wrapper.cdll.tms_set_interesting_region(True)
            # Align with GPU version semantics: memory allocated inside the
            # disable() region is released on exit (on GPU, del pool frees it;
            # on NPU, _npu_releasePool alone does not, so empty_cache() is
            # required). Must run AFTER tms_set_interesting_region(True): the
            # pluggable-allocator free path (tms_torch_free) asserts that the
            # region is interesting, and empty_cache() frees cached blocks of
            # all pools, including freed TMS ones. Blocks still referenced by
            # live tensors (e.g. paused TMS allocations) are not freed by
            # empty_cache(), so paused address spaces are left intact.
            torch.npu.empty_cache()

    def pause(self, tag: Optional[str]):
        tag_bytes = tag.encode("utf-8") if tag else None
        self._binary_wrapper.cdll.tms_pause(tag_bytes)

    def resume(self, tag: Optional[str]):
        tag_bytes = tag.encode("utf-8") if tag else None
        self._binary_wrapper.cdll.tms_resume(tag_bytes)

    def get_cpu_backup(self, x: torch.Tensor, zero_copy: bool = False):
        assert x.device.type == "npu", f"{x.device=}"
        assert x.is_contiguous(), f"{x.shape=} {x.stride=} {x.dtype=}"

        nbytes = x.nbytes
        gpu_ptr = ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
        cpu_ptr = self._binary_wrapper.cdll.tms_get_cpu_backup_pointer(
            gpu_ptr, nbytes
        )
        if not cpu_ptr:
            return None

        np_untyped = np.ctypeslib.as_array(cpu_ptr, shape=(nbytes,))
        assert np_untyped.dtype == np.uint8, f"{np_untyped.dtype=} {np_untyped.shape=}"

        ans_untyped = torch.from_numpy(np_untyped)
        ans = ans_untyped.view(x.dtype).view(x.shape)

        # For simplicity and safety
        if not zero_copy:
            ans = ans.clone()

        assert ans.device == torch.device("cpu"), f"{ans.device=}"
        assert ans.dtype == x.dtype, f"{ans.dtype=} {x.dtype=}"
        assert ans.shape == x.shape, f"{ans.shape=} {x.shape=}"
        assert ans.stride() == x.stride(), f"{ans.stride=} {x.stride=}"
        return ans


def _sanity_checks():
    if "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        raise RuntimeError(
            "TorchMemorySaver is disabled for the current process because expandable_segments is not supported yet."
        )
