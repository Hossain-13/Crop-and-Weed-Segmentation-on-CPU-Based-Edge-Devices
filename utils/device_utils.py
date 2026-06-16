"""Device helpers for CPU, CUDA, and DirectML.

Provides utilities for device selection, validation, and cache management across
different hardware backends.
"""

from __future__ import annotations

import gc
import torch


def get_device(name: str) -> torch.device:
    """Get a torch.device instance for the specified device name.
    
    Args:
        name: Device name: 'cpu', 'cuda', or 'dml'
        
    Returns:
        torch.device instance
        
    Raises:
        RuntimeError: If CUDA requested but not available
        ImportError: If DML requested but torch_directml not installed
        ValueError: If unknown device name
    """
    key = name.lower()

    if key == "cpu":
        return torch.device("cpu")

    if key == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")

    if key == "dml":
        try:
            import torch_directml
        except ImportError as exc:
            raise ImportError("torch-directml is not installed, so device='dml' cannot be used.") from exc
        return torch_directml.device()

    raise ValueError(f"Unknown device '{name}'. Use cpu, cuda, or dml.")


def describe_device(name: str) -> str:
    """Get a human-readable description of the device.
    
    Args:
        name: Device name: 'cpu', 'cuda', or 'dml'
        
    Returns:
        Description string
    """
    key = name.lower()

    if key == "cpu":
        return "CPU"

    if key == "cuda":
        if not torch.cuda.is_available():
            return "CUDA requested but unavailable"
        index = torch.cuda.current_device()
        return f"CUDA:{index} {torch.cuda.get_device_name(index)}"

    if key == "dml":
        return "DirectML privateuseone device"

    return f"Unknown device: {name}"


def is_cuda_device(name: str) -> bool:
    """Check if device name refers to CUDA.
    
    Args:
        name: Device name: 'cpu', 'cuda', or 'dml'
        
    Returns:
        True if CUDA, False otherwise
    """
    return name.lower() == "cuda"


def is_dml_device(name: str) -> bool:
    """Check if device name refers to DirectML.
    
    Args:
        name: Device name: 'cpu', 'cuda', or 'dml'
        
    Returns:
        True if DirectML, False otherwise
    """
    return name.lower() == "dml"


def is_cpu_device(name: str) -> bool:
    """Check if device name refers to CPU.
    
    Args:
        name: Device name: 'cpu', 'cuda', or 'dml'
        
    Returns:
        True if CPU, False otherwise
    """
    return name.lower() == "cpu"


def maybe_enable_cuda_benchmark(device_name: str) -> None:
    """Enable CUDA benchmarking if device is CUDA.
    
    Should be called after device selection to improve CUDA performance
    for deterministic input sizes.
    
    Args:
        device_name: Device name: 'cpu', 'cuda', or 'dml'
    """
    if is_cuda_device(device_name):
        torch.backends.cudnn.benchmark = True


def clear_device_cache(device_name: str) -> None:
    """Clear device-specific cache and collect garbage.
    
    Helps manage memory across training/validation/test phases.
    
    Args:
        device_name: Device name: 'cpu', 'cuda', or 'dml'
    """
    gc.collect()
    if is_cuda_device(device_name):
        torch.cuda.empty_cache()


def move_optimizer_state_to_device(optimizer, device) -> None:
    """Move optimizer state tensors to the specified device.
    
    Args:
        optimizer: PyTorch optimizer instance
        device: Target device
    """
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)