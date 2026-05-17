from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .activation_capture import ActivationCapture


@dataclass
class SAEFeatureBatch:
    images: torch.Tensor
    logits: torch.Tensor
    acts: torch.Tensor
    z: torch.Tensor
    image_feature_max: torch.Tensor


class SAEFeatureExtractor:
    """Extract ResNet layer activations and corresponding SAE feature activations."""

    def __init__(self, model: nn.Module, sae: nn.Module, target_layer: nn.Module, device: str | torch.device) -> None:
        self.model = model
        self.sae = sae
        self.target_layer = target_layer
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.sae.to(self.device).eval()

    @torch.no_grad()
    def extract_batch(self, images: torch.Tensor) -> SAEFeatureBatch:
        self.model.eval()
        self.sae.eval()
        images = images.to(self.device, non_blocking=True)
        with ActivationCapture(self.target_layer) as capture:
            logits = self.model(images)
            acts = capture.activation

        z = self.encode_activations(acts)
        image_feature_max = z.amax(dim=(1, 2))
        return SAEFeatureBatch(images=images, logits=logits, acts=acts, z=z, image_feature_max=image_feature_max)

    @torch.no_grad()
    def encode_activations(self, acts: torch.Tensor) -> torch.Tensor:
        if acts.ndim != 4:
            raise ValueError(f"Expected layer activations with shape [B, C, H, W], got {tuple(acts.shape)}")
        batch_size, channels, height, width = acts.shape
        flat_acts = acts.permute(0, 2, 3, 1).reshape(-1, channels)
        _, z_flat = self.sae(flat_acts)
        hidden_dim = int(getattr(self.sae, "hidden_dim", z_flat.shape[-1]))
        return z_flat.reshape(batch_size, height, width, hidden_dim)

    @torch.no_grad()
    def decode_features(self, z: torch.Tensor, channels: int | None = None) -> torch.Tensor:
        if z.ndim != 4:
            raise ValueError(f"Expected SAE features with shape [B, H, W, hidden_dim], got {tuple(z.shape)}")
        batch_size, height, width, hidden_dim = z.shape
        z_flat = z.reshape(-1, hidden_dim)
        x_hat_flat = self.sae.decoder(z_flat)
        decoded_channels = int(channels or x_hat_flat.shape[-1])
        return x_hat_flat.reshape(batch_size, height, width, decoded_channels).permute(0, 3, 1, 2).contiguous()
