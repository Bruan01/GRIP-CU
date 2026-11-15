"""Opt-in allocator maintenance; no changes to model, optimizer or RNG state."""
import json
import os

import torch
from transformers import TrainerCallback


class CudaCacheMaintenanceCallback(TrainerCallback):
    """Release unused cached blocks after an optimizer step, once per step.

    Using Trainer's torch_empty_cache_steps can run during every microbatch
    sharing a global_step. This callback runs only at the optimizer boundary.
    """

    def on_step_end(self, args, state, control, **kwargs):
        if not torch.cuda.is_available():
            return control
        allocated_before = torch.cuda.memory_allocated()
        reserved_before = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        print('[cuda-cache] ' + json.dumps(dict(
            step=state.global_step,
            allocated_before=allocated_before,
            allocated_after=torch.cuda.memory_allocated(),
            reserved_before=reserved_before,
            reserved_after=torch.cuda.memory_reserved(),
            device_free_bytes=free_bytes,
            device_total_bytes=total_bytes,
        )), flush=True)
        return control


def attach_cuda_cache_maintenance(trainer):
    if os.environ.get('GRIP_CUDA_CACHE_MAINTENANCE') == '1':
        trainer.add_callback(CudaCacheMaintenanceCallback())
        print('[cuda-cache] enabled: release unused cache after each optimizer step', flush=True)
