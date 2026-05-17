from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import importlib.util

import numpy as np
import torch

from .feature_ablation import FeatureAblationResult
from .feature_extractor import SAEFeatureExtractor


@dataclass
class FeatureCluster:
    cluster_id: int
    feature_ids: list[int]
    size: int


class FeatureClustering:
    def __init__(self, extractor: SAEFeatureExtractor) -> None:
        self.extractor = extractor

    def _cluster_matrix(self, matrix: np.ndarray, feature_ids: Sequence[int], num_clusters: int) -> list[FeatureCluster]:
        if importlib.util.find_spec("sklearn.cluster") is None:
            raise ImportError(
                "Feature clustering requires scikit-learn. Install it with `pip install scikit-learn` "
                "or run with --no-clustering."
            )
        from sklearn.cluster import AgglomerativeClustering

        if len(feature_ids) == 0:
            return []
        if len(feature_ids) == 1:
            return [FeatureCluster(cluster_id=0, feature_ids=[int(feature_ids[0])], size=1)]
        n_clusters = max(1, min(int(num_clusters), len(feature_ids)))
        labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(matrix)
        clusters: list[FeatureCluster] = []
        for cluster_id in sorted(set(int(label) for label in labels)):
            members = [int(feature_ids[i]) for i, label in enumerate(labels) if int(label) == cluster_id]
            clusters.append(FeatureCluster(cluster_id=cluster_id, feature_ids=members, size=len(members)))
        return sorted(clusters, key=lambda cluster: cluster.size, reverse=True)

    @torch.no_grad()
    def collect_z_max_matrix(self, loader, feature_ids: Sequence[int] | None = None, target_class_id: int | None = None) -> np.ndarray:
        device = self.extractor.device
        rows: list[np.ndarray] = []
        for images, labels in loader:
            labels = labels.to(device, non_blocking=True)
            batch = self.extractor.extract_batch(images)
            z_max = batch.image_feature_max
            if target_class_id is not None:
                mask = labels == target_class_id
                if not mask.any():
                    continue
                z_max = z_max[mask]
            if feature_ids is not None:
                z_max = z_max[:, [int(feature_id) for feature_id in feature_ids]]
            rows.append(z_max.detach().cpu().numpy())
        if not rows:
            raise ValueError("No activation rows were collected for clustering.")
        return np.concatenate(rows, axis=0)

    @torch.no_grad()
    def cluster_by_activations(
        self,
        loader,
        feature_ids: Sequence[int],
        num_clusters: int = 8,
        target_class_id: int | None = None,
    ) -> list[FeatureCluster]:
        feature_ids = [int(feature_id) for feature_id in feature_ids]
        z_max = self.collect_z_max_matrix(loader, feature_ids=feature_ids, target_class_id=target_class_id)
        feature_matrix = z_max.T
        return self._cluster_matrix(feature_matrix, feature_ids, num_clusters)

    def cluster_by_impact(self, impact_vectors: dict[int, Sequence[float]], num_clusters: int = 8) -> list[FeatureCluster]:
        feature_ids = sorted(int(feature_id) for feature_id in impact_vectors)
        if not feature_ids:
            return []
        matrix = np.asarray([impact_vectors[feature_id] for feature_id in feature_ids], dtype=np.float32)
        return self._cluster_matrix(matrix, feature_ids, num_clusters)

    def cluster_ablation_results(self, results: Sequence[FeatureAblationResult], num_clusters: int = 8) -> list[FeatureCluster]:
        vectors = {
            result.feature_id: [
                result.mean_delta_logit,
                result.mean_delta_probability,
                result.prediction_flip_rate,
                result.mean_confidence_drop,
            ]
            for result in results
        }
        return self.cluster_by_impact(vectors, num_clusters=num_clusters)
