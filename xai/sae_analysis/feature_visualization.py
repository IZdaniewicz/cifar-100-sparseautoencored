from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .feature_extractor import SAEFeatureExtractor

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def denormalize_image(image: torch.Tensor) -> torch.Tensor:
    return (image.detach().cpu() * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1)


def tensor_to_numpy_image(image: torch.Tensor) -> np.ndarray:
    return denormalize_image(image).permute(1, 2, 0).numpy()


class FeatureVisualizer:
    def __init__(self, extractor: SAEFeatureExtractor, output_root: str | Path) -> None:
        self.extractor = extractor
        self.output_root = Path(output_root)

    @torch.no_grad()
    def collect_top_images_for_feature_and_class(self, loader, target_class_id: int, feature_id: int, top_k: int = 10) -> list[dict[str, Any]]:
        hidden_dim = int(getattr(self.extractor.sae, "hidden_dim"))
        if feature_id < 0 or feature_id >= hidden_dim:
            raise ValueError(f"feature_id={feature_id} is outside valid range [0, {hidden_dim - 1}].")
        device = self.extractor.device
        candidates: list[dict[str, Any]] = []
        for images, labels in loader:
            labels = labels.to(device, non_blocking=True)
            class_mask = labels == target_class_id
            if not class_mask.any():
                continue
            batch = self.extractor.extract_batch(images)
            feature_maps = batch.z[..., feature_id]
            image_scores = feature_maps.amax(dim=(1, 2))
            for batch_index in torch.where(class_mask)[0].tolist():
                candidates.append(
                    {
                        "image": batch.images[batch_index].detach().cpu(),
                        "label": int(labels[batch_index].item()),
                        "activation": float(image_scores[batch_index].item()),
                        "feature_map": feature_maps[batch_index].detach().cpu(),
                    }
                )
        if not candidates:
            raise ValueError(f"No samples for class id={target_class_id} were found while collecting visualizations.")
        return sorted(candidates, key=lambda item: item["activation"], reverse=True)[:top_k]

    def save_feature_visualizations(
        self,
        items: Sequence[dict[str, Any]],
        feature_id: int,
        class_id: int,
        class_name: str,
        activation_stats: Any | None = None,
        ablation_stats: Any | None = None,
    ) -> Path:
        feature_dir = self.output_root / f"class_{class_name}" / f"feature_{feature_id}"
        feature_dir.mkdir(parents=True, exist_ok=True)
        saved_files: list[str] = []

        for rank, item in enumerate(items, start=1):
            image_np = tensor_to_numpy_image(item["image"])
            image_h, image_w = image_np.shape[:2]
            heatmap = item["feature_map"].unsqueeze(0).unsqueeze(0)
            heatmap = F.interpolate(heatmap, size=(image_h, image_w), mode="bilinear", align_corners=False).squeeze().numpy()
            heatmap_min = float(heatmap.min())
            heatmap_max = float(heatmap.max())
            heatmap_norm = (heatmap - heatmap_min) / (heatmap_max - heatmap_min) if heatmap_max > heatmap_min else np.zeros_like(heatmap)

            image_path = feature_dir / f"{rank:02d}_image.png"
            heatmap_path = feature_dir / f"{rank:02d}_heatmap.png"
            overlay_path = feature_dir / f"{rank:02d}_overlay.png"

            self._save_image(image_path, image_np, f"{class_name} | feature {feature_id} | act={item['activation']:.4f}")
            self._save_heatmap(heatmap_path, heatmap_norm, f"Heatmap | feature {feature_id} | act={item['activation']:.4f}")
            self._save_overlay(overlay_path, image_np, heatmap_norm, f"{class_name} | feature {feature_id} | act={item['activation']:.4f}")
            saved_files.extend([image_path.name, heatmap_path.name, overlay_path.name])

        metadata = {
            "feature_id": int(feature_id),
            "class_id": int(class_id),
            "class_name": class_name,
            "activation_stats": self._serializable(activation_stats),
            "ablation_stats": self._serializable(ablation_stats),
            "saved_files": saved_files,
        }
        with (feature_dir / "metadata.json").open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)
        return feature_dir

    def _save_image(self, path: Path, image_np: np.ndarray, title: str) -> None:
        plt.figure(figsize=(4, 4))
        plt.imshow(image_np)
        plt.axis("off")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

    def _save_heatmap(self, path: Path, heatmap: np.ndarray, title: str) -> None:
        plt.figure(figsize=(4, 4))
        plt.imshow(heatmap, cmap="jet")
        plt.axis("off")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

    def _save_overlay(self, path: Path, image_np: np.ndarray, heatmap: np.ndarray, title: str) -> None:
        plt.figure(figsize=(4, 4))
        plt.imshow(image_np)
        plt.imshow(heatmap, cmap="jet", alpha=0.45)
        plt.axis("off")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

    def _serializable(self, value: Any) -> Any:
        if value is None:
            return None
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, dict):
            return value
        return str(value)
