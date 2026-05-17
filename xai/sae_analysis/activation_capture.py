from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class ActivationCapture:
    """Context manager that captures the output of one module forward hook."""

    def __init__(self, target_layer: nn.Module, detach: bool = False) -> None:
        self.target_layer = target_layer
        self.detach = detach
        self._activation: Optional[torch.Tensor] = None
        self._hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None

    def __enter__(self) -> "ActivationCapture":
        self.register()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.remove()

    def _hook_fn(self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self._activation = output.detach() if self.detach else output

    def register(self) -> None:
        if self._hook_handle is not None:
            return
        self._activation = None
        self._hook_handle = self.target_layer.register_forward_hook(self._hook_fn)

    def remove(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    @property
    def activation(self) -> torch.Tensor:
        if self._activation is None:
            raise RuntimeError(
                "No activation was captured. Run a forward pass through the model "
                "inside the ActivationCapture context and make sure the target layer is used."
            )
        return self._activation
