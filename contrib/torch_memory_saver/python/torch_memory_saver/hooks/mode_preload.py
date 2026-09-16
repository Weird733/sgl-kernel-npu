import logging
import os
from contextlib import contextmanager

import torch
from torch_memory_saver.hooks.base import HookUtilBase
from torch_memory_saver.utils import get_binary_path_from_package

logger = logging.getLogger(__name__)


class HookUtilModePreload(HookUtilBase):
    def get_path_binary(self):
        env_ld_preload = os.environ.get("LD_PRELOAD", "")
        interest_paths = [
            p for p in env_ld_preload.split(":") if "torch_memory_saver" in p
        ]
        assert len(interest_paths) == 1, (
            f"TorchMemorySaver observes invalid LD_PRELOAD. "
            f"You can use configure_subprocess() utility, "
            f"or directly specify `LD_PRELOAD=/path/to/torch_memory_saver_cpp.some-postfix.so python your_script.py. "
            f'(LD_PRELOAD="{env_ld_preload}" process_id={os.getpid()})'
        )
        return interest_paths[0]


@contextmanager
def configure_subprocess():
    """Configure environment variables for subprocesses. Only needed for hook_mode=preload."""
    with _change_env(
        "LD_PRELOAD",
        str(get_binary_path_from_package("torch_memory_saver_hook_mode_preload")),
    ):
        yield


@contextmanager
def _change_env(key: str, value: str):
    os.environ[key] = value
    logger.debug(f"change_env set key={key} value={value}")
    try:
        yield
    finally:
        assert os.environ[key] == value
        # Align with upstream: leave env keys unset on exit, since it is not
        # possible to detect if the original value was unset or empty.
        os.environ.pop(key, None)
        logger.debug(f"change_env restore key={key} (unset)")
