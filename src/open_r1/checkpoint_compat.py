import importlib
import logging
from functools import wraps

LOGGER = logging.getLogger(__name__)
_PATCHED = False


_DEEPSPEED_SAFE_GLOBALS = (
    ("deepspeed.runtime.config", "DtypeEnum"),
    ("deepspeed.runtime.zero.config", "ZeroStageEnum"),
    ("deepspeed.runtime.zero.offload_config", "OffloadDeviceEnum"),
    ("deepspeed.runtime.zero.partition_parameters", "ZeroParamType"),
    ("deepspeed.runtime.zero.partition_parameters", "ZeroParamStatus"),
    ("deepspeed.runtime.zero.partitioned_param_coordinator", "ZeRoTraceMode"),
    ("deepspeed.runtime.swap_tensor.partitioned_param_swapper", "PartitionedParamStatus"),
)


def _register_safe_globals(torch_module) -> None:
    add_safe_globals = getattr(torch_module.serialization, "add_safe_globals", None)
    if add_safe_globals is None:
        return

    safe_globals = []
    for module_name, attr_name in _DEEPSPEED_SAFE_GLOBALS:
        try:
            module = importlib.import_module(module_name)
            safe_globals.append(getattr(module, attr_name))
        except Exception:
            continue

    if not safe_globals:
        return

    try:
        add_safe_globals(safe_globals)
    except Exception as exc:
        LOGGER.debug("Failed to register DeepSpeed safe globals: %s", exc)



def _patch_deepspeed_checkpoint_engine(torch_module) -> None:
    try:
        import deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine as torch_checkpoint_engine
    except Exception:
        return

    current_load = torch_checkpoint_engine.TorchCheckpointEngine.load
    if getattr(current_load, "_open_r1_weights_only_compat", False):
        return

    @wraps(current_load)
    def patched_load(self, path: str, map_location=None):
        torch_checkpoint_engine.logger.info(f"[Torch] Loading checkpoint from {path}...")
        try:
            partition = torch_module.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            partition = torch_module.load(path, map_location=map_location)
        torch_checkpoint_engine.logger.info(f"[Torch] Loaded checkpoint from {path}.")
        return partition

    patched_load._open_r1_weights_only_compat = True
    torch_checkpoint_engine.TorchCheckpointEngine.load = patched_load



def enable_deepspeed_torch_load_compat() -> None:
    global _PATCHED
    if _PATCHED:
        return

    try:
        import torch
    except Exception:
        return

    _register_safe_globals(torch)
    _patch_deepspeed_checkpoint_engine(torch)
    _PATCHED = True
