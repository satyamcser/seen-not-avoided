"""Shared-GPU etiquette for a shared multi-user GPU server (no effect unless the env vars are set).

AI899_GPU_CAP_GB=45   -> torch.cuda.set_per_process_memory_fraction(cap / total) for this process
AI899_GPU_MIN_FREE=10 -> before each clip, wait while the whole GPU has less than this many GB free
"""
import os
import time

import torch


def setup():
    cap = os.environ.get("AI899_GPU_CAP_GB")
    if cap and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) / total))
        print(f"gpu_guard: memory cap {cap} GB of {total:.0f} GB", flush=True)


def wait_for_room():
    need = os.environ.get("AI899_GPU_MIN_FREE")
    if not need or not torch.cuda.is_available():
        return
    while True:
        free = torch.cuda.mem_get_info()[0] / 2**30
        if free >= float(need):
            return
        print(f"gpu_guard: only {free:.1f} GB free on the GPU, pausing 120 s", flush=True)
        time.sleep(120)
