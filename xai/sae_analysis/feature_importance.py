from __future__ import annotations

from dataclasses import dataclass

import torch

from .feature_extractor import SAEFeatureExtractor


@dataclass
class FeatureActivationStats:
    feature_id: int
    class_id: int
    frequency: float
    mean_max_activation: float
    score: float
    selectivity: float | None = None


class FeatureActivationAnalyzer:
    def __init__(self, extractor: SAEFeatureExtractor, activation_threshold: float = 1e-3) -> None:
        self.extractor = extractor
        self.activation_threshold = activation_threshold

    @torch.no_grad()
    def analyze_class(self, target_class_id: int, loader) -> list[FeatureActivationStats]:
        hidden_dim = int(getattr(self.extractor.sae, "hidden_dim"))
        device = self.extractor.device
        class_active_counts = torch.zeros(hidden_dim, device=device)
        class_activation_sums = torch.zeros(hidden_dim, device=device)
        other_activation_sums = torch.zeros(hidden_dim, device=device)
        total_class = 0
        total_other = 0

        for images, labels in loader:
            labels = labels.to(device, non_blocking=True)
            batch = self.extractor.extract_batch(images)
            max_acts = batch.image_feature_max
            class_mask = labels == target_class_id
            other_mask = ~class_mask

            if class_mask.any():
                selected = max_acts[class_mask]
                class_active_counts += (selected > self.activation_threshold).float().sum(dim=0)
                class_activation_sums += selected.sum(dim=0)
                total_class += selected.shape[0]
            if other_mask.any():
                other = max_acts[other_mask]
                other_activation_sums += other.sum(dim=0)
                total_other += other.shape[0]

        if total_class == 0:
            raise ValueError(f"No samples for class id={target_class_id} were found in the loader.")

        frequency = class_active_counts / total_class
        mean_class = class_activation_sums / total_class
        score = frequency * mean_class
        mean_other = other_activation_sums / max(total_other, 1)
        selectivity = mean_class - mean_other if total_other > 0 else torch.zeros_like(mean_class)

        stats = [
            FeatureActivationStats(
                feature_id=i,
                class_id=target_class_id,
                frequency=float(frequency[i].item()),
                mean_max_activation=float(mean_class[i].item()),
                score=float(score[i].item()),
                selectivity=float(selectivity[i].item()) if total_other > 0 else None,
            )
            for i in range(hidden_dim)
        ]
        return sorted(stats, key=lambda item: item.score, reverse=True)

    @torch.no_grad()
    def analyze_all_classes(self, loader) -> dict[int, list[FeatureActivationStats]]:
        class_ids: set[int] = set()
        for _, labels in loader:
            class_ids.update(int(x) for x in labels.tolist())
        return {class_id: self.analyze_class(class_id, loader) for class_id in sorted(class_ids)}
