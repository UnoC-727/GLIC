"""Checkpoint formats used by GLIC training and evaluation."""

from typing import Dict

import torch


def load_state_dict_from_checkpoint(checkpoint_path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    """Read a released state dict or a training checkpoint without relaxing strict loading."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise ValueError(f"Invalid state_dict in checkpoint: {checkpoint_path}")

    if state_dict and all(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {key[len("module."):]: value for key, value in state_dict.items()}

    return state_dict
