from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from .feature_extractor import SAEFeatureExtractor


class ResNetTail(nn.Module):
    """Tail of torchvision ResNet after layer3."""

    def __init__(self, resnet: nn.Module) -> None:
        super().__init__()
        for name in ("layer4", "avgpool", "fc"):
            if not hasattr(resnet, name):
                raise ValueError(f"ResNetTail requires model.{name}; got {type(resnet).__name__}.")
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        self.fc = resnet.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


@dataclass
class FeatureAblationResult:
    feature_id: int
    class_id: int
    mean_delta_logit: float
    mean_delta_probability: float
    prediction_flip_rate: float
    original_accuracy: float
    ablated_accuracy: float
    num_samples: int
    mean_delta_true_class_logit: float = 0.0
    mean_confidence_drop: float = 0.0
    reconstruction_delta_logit: float = 0.0
    reconstruction_delta_probability: float = 0.0
    reconstructed_accuracy: float = 0.0


@dataclass
class FeatureGroupAblationResult:
    group_id: int | str
    feature_ids: list[int]
    class_id: int
    mean_delta_logit: float
    mean_delta_probability: float
    prediction_flip_rate: float
    original_accuracy: float
    ablated_accuracy: float
    num_samples: int
    mean_delta_true_class_logit: float = 0.0
    mean_confidence_drop: float = 0.0
    reconstruction_delta_logit: float = 0.0
    reconstruction_delta_probability: float = 0.0
    reconstructed_accuracy: float = 0.0


class FeatureAblationAnalyzer:
    def __init__(self, extractor: SAEFeatureExtractor, model_tail: nn.Module) -> None:
        self.extractor = extractor
        self.model_tail = model_tail.to(extractor.device).eval()

    def _validate_feature_ids(self, feature_ids: Sequence[int]) -> list[int]:
        hidden_dim = int(getattr(self.extractor.sae, "hidden_dim"))
        ids = [int(feature_id) for feature_id in feature_ids]
        invalid = [feature_id for feature_id in ids if feature_id < 0 or feature_id >= hidden_dim]
        if invalid:
            raise ValueError(f"Feature ids out of range [0, {hidden_dim - 1}]: {invalid}")
        return ids

    @torch.no_grad()
    def _analyze_ids(self, feature_ids: Sequence[int], target_class_id: int, loader) -> dict[str, float]:
        feature_ids = self._validate_feature_ids(feature_ids)
        device = self.extractor.device
        sums = {
            "delta_logit": 0.0,
            "delta_prob": 0.0,
            "delta_true_logit": 0.0,
            "confidence_drop": 0.0,
            "recon_delta_logit": 0.0,
            "recon_delta_prob": 0.0,
            "flips": 0.0,
            "orig_correct": 0.0,
            "ablated_correct": 0.0,
            "recon_correct": 0.0,
            "n": 0.0,
        }

        for images, labels in loader:
            labels = labels.to(device, non_blocking=True)
            class_mask = labels == target_class_id
            if not class_mask.any():
                continue

            batch = self.extractor.extract_batch(images)
            original_logits = batch.logits
            decoded = self.extractor.decode_features(batch.z, channels=batch.acts.shape[1])
            reconstructed_logits = self.model_tail(decoded)

            z_ablated = batch.z.clone()
            z_ablated[..., feature_ids] = 0
            decoded_ablated = self.extractor.decode_features(z_ablated, channels=batch.acts.shape[1])
            ablated_logits = self.model_tail(decoded_ablated)

            original_logits = original_logits[class_mask]
            reconstructed_logits = reconstructed_logits[class_mask]
            ablated_logits = ablated_logits[class_mask]
            selected_labels = labels[class_mask]
            n = int(selected_labels.numel())

            original_probs = original_logits.softmax(dim=1)
            reconstructed_probs = reconstructed_logits.softmax(dim=1)
            ablated_probs = ablated_logits.softmax(dim=1)
            original_preds = original_logits.argmax(dim=1)
            reconstructed_preds = reconstructed_logits.argmax(dim=1)
            ablated_preds = ablated_logits.argmax(dim=1)

            target_index = torch.full((n, 1), int(target_class_id), device=device, dtype=torch.long)
            true_index = selected_labels[:, None]
            sums["delta_logit"] += (original_logits.gather(1, target_index) - ablated_logits.gather(1, target_index)).sum().item()
            sums["delta_prob"] += (original_probs.gather(1, target_index) - ablated_probs.gather(1, target_index)).sum().item()
            sums["delta_true_logit"] += (original_logits.gather(1, true_index) - ablated_logits.gather(1, true_index)).sum().item()
            sums["recon_delta_logit"] += (original_logits.gather(1, target_index) - reconstructed_logits.gather(1, target_index)).sum().item()
            sums["recon_delta_prob"] += (original_probs.gather(1, target_index) - reconstructed_probs.gather(1, target_index)).sum().item()
            orig_conf = original_probs.gather(1, original_preds[:, None])
            ablated_same_conf = ablated_probs.gather(1, original_preds[:, None])
            sums["confidence_drop"] += (orig_conf - ablated_same_conf).sum().item()
            sums["flips"] += (original_preds != ablated_preds).float().sum().item()
            sums["orig_correct"] += (original_preds == selected_labels).float().sum().item()
            sums["ablated_correct"] += (ablated_preds == selected_labels).float().sum().item()
            sums["recon_correct"] += (reconstructed_preds == selected_labels).float().sum().item()
            sums["n"] += n

        if sums["n"] == 0:
            raise ValueError(f"No samples for class id={target_class_id} were found in the loader.")
        return {key: value / sums["n"] if key != "n" else int(value) for key, value in sums.items()}

    @torch.no_grad()
    def analyze_feature_for_class(self, feature_id: int, target_class_id: int, loader) -> FeatureAblationResult:
        metrics = self._analyze_ids([feature_id], target_class_id, loader)
        return FeatureAblationResult(
            feature_id=int(feature_id),
            class_id=int(target_class_id),
            mean_delta_logit=metrics["delta_logit"],
            mean_delta_probability=metrics["delta_prob"],
            prediction_flip_rate=metrics["flips"],
            original_accuracy=metrics["orig_correct"],
            ablated_accuracy=metrics["ablated_correct"],
            num_samples=metrics["n"],
            mean_delta_true_class_logit=metrics["delta_true_logit"],
            mean_confidence_drop=metrics["confidence_drop"],
            reconstruction_delta_logit=metrics["recon_delta_logit"],
            reconstruction_delta_probability=metrics["recon_delta_prob"],
            reconstructed_accuracy=metrics["recon_correct"],
        )

    @torch.no_grad()
    def analyze_features_for_class(self, feature_ids: Sequence[int], target_class_id: int, loader) -> list[FeatureAblationResult]:
        results = [self.analyze_feature_for_class(feature_id, target_class_id, loader) for feature_id in feature_ids]
        return sorted(results, key=lambda item: item.mean_delta_logit, reverse=True)


class FeatureGroupAnalyzer:
    def __init__(self, ablation_analyzer: FeatureAblationAnalyzer) -> None:
        self.ablation_analyzer = ablation_analyzer

    @torch.no_grad()
    def analyze_group_for_class(
        self,
        group_id: int | str,
        feature_ids: Sequence[int],
        target_class_id: int,
        loader,
    ) -> FeatureGroupAblationResult:
        metrics = self.ablation_analyzer._analyze_ids(feature_ids, target_class_id, loader)
        return FeatureGroupAblationResult(
            group_id=group_id,
            feature_ids=[int(feature_id) for feature_id in feature_ids],
            class_id=int(target_class_id),
            mean_delta_logit=metrics["delta_logit"],
            mean_delta_probability=metrics["delta_prob"],
            prediction_flip_rate=metrics["flips"],
            original_accuracy=metrics["orig_correct"],
            ablated_accuracy=metrics["ablated_correct"],
            num_samples=metrics["n"],
            mean_delta_true_class_logit=metrics["delta_true_logit"],
            mean_confidence_drop=metrics["confidence_drop"],
            reconstruction_delta_logit=metrics["recon_delta_logit"],
            reconstruction_delta_probability=metrics["recon_delta_prob"],
            reconstructed_accuracy=metrics["recon_correct"],
        )

    @torch.no_grad()
    def analyze_groups_for_class(self, groups: dict[int | str, Sequence[int]], target_class_id: int, loader) -> list[FeatureGroupAblationResult]:
        results = [self.analyze_group_for_class(group_id, ids, target_class_id, loader) for group_id, ids in groups.items() if ids]
        return sorted(results, key=lambda item: item.mean_delta_logit, reverse=True)
