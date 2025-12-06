import torch
from typing import Any

def to_device(data: Any, device: torch.device) -> Any:
    """
    Recursively move data to device.
    
    Args:
        data: tensor, tuple, list, or dict
        device: target device
        
    Returns:
        data on device
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, (tuple, list)):
        return type(data)(to_device(x, device) for x in data)
    elif isinstance(data, dict):
        return {k: to_device(v, device) for v in data.values()}
    else:
        return data
