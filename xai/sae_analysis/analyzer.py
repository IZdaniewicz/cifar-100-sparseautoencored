from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .feature_ablation import FeatureAblationAnalyzer, FeatureGroupAnalyzer, ResNetTail
from .feature_clustering import FeatureCluster, FeatureClustering
from .feature_extractor import SAEFeatureExtractor
from .feature_importance import FeatureActivationAnalyzer, FeatureActivationStats
from .feature_visualization import FeatureVisualizer
from .report_writer import ReportWriter


class SAEFeatureAnalyzer:
    def __init__(
        self,
        model: nn.Module,
        sae: nn.Module,
        target_layer: nn.Module,
        class_names: list[str],
        device: str,
        output_root: str = "./xai_results",
    ) -> None:
        resolved_device = self._resolve_device(device)
        self.model = model.to(resolved_device).eval()
        self.sae = sae.to(resolved_device).eval()
        self.target_layer = target_layer
        self.class_names = class_names
        self.device = resolved_device
        self.output_root = Path(output_root)
        self.extractor = SAEFeatureExtractor(self.model, self.sae, self.target_layer, self.device)
        self.ablation_analyzer = FeatureAblationAnalyzer(self.extractor, ResNetTail(self.model))
        self.group_analyzer = FeatureGroupAnalyzer(self.ablation_analyzer)
        self.clusterer = FeatureClustering(self.extractor)
        self.visualizer = FeatureVisualizer(self.extractor, self.output_root)

    def analyze_class(
        self,
        class_name: str,
        loader,
        dataset,
        top_n_activation_features: int = 50,
        top_n_ablation_features: int = 20,
        top_k_images: int = 10,
        activation_threshold: float = 1e-3,
        run_clustering: bool = True,
        num_clusters: int = 8,
    ) -> dict[str, Any]:
        class_id = self._class_id(class_name, dataset)
        output_dir = self.output_root / f"class_{class_name}"
        writer = ReportWriter(output_dir)

        print(f"Target class: {class_name} | id={class_id}")
        activation_analyzer = FeatureActivationAnalyzer(self.extractor, activation_threshold=activation_threshold)
        activation_stats = activation_analyzer.analyze_class(class_id, loader)
        top_activation_stats = activation_stats[:top_n_activation_features]
        candidate_ids = [item.feature_id for item in top_activation_stats]

        print("\nTop activation features:")
        for item in top_activation_stats[:10]:
            print(f"feature={item.feature_id:4d} | freq={item.frequency:.2f} | mean_max={item.mean_max_activation:.4f} | score={item.score:.4f}")

        print(f"\nRunning causal ablation for top {len(candidate_ids)} activation features...")
        ablation_results = self.ablation_analyzer.analyze_features_for_class(candidate_ids, class_id, loader)
        top_ablation_results = ablation_results[:top_n_ablation_features]
        ablation_by_feature = {item.feature_id: item for item in ablation_results}
        activation_by_feature = {item.feature_id: item for item in activation_stats}

        print("\nTop causal features:")
        for item in top_ablation_results[:10]:
            print(f"feature={item.feature_id:4d} | delta_logit={item.mean_delta_logit:.4f} | delta_prob={item.mean_delta_probability:.4f} | flip_rate={item.prediction_flip_rate:.4f}")

        for item in top_ablation_results:
            print(f"Saving visualizations for feature {item.feature_id}...")
            top_items = self.visualizer.collect_top_images_for_feature_and_class(loader, class_id, item.feature_id, top_k=top_k_images)
            self.visualizer.save_feature_visualizations(
                top_items,
                feature_id=item.feature_id,
                class_id=class_id,
                class_name=class_name,
                activation_stats=activation_by_feature.get(item.feature_id),
                ablation_stats=ablation_by_feature.get(item.feature_id),
            )

        clusters: list[FeatureCluster] = []
        group_results = []
        if run_clustering and candidate_ids:
            print("\nRunning clustering...")
            try:
                clusters = self.clusterer.cluster_by_activations(loader, candidate_ids, num_clusters=num_clusters, target_class_id=class_id)
                groups = {cluster.cluster_id: cluster.feature_ids for cluster in clusters}
                group_results = self.group_analyzer.analyze_groups_for_class(groups, class_id, loader)
                print("\nTop groups:")
                for item in group_results[:10]:
                    print(f"group={item.group_id} | size={len(item.feature_ids)} | delta_logit={item.mean_delta_logit:.4f} | flip_rate={item.prediction_flip_rate:.4f}")
            except ImportError as exc:
                print(f"WARNING: {exc}")

        config = {
            "class_name": class_name,
            "class_id": class_id,
            "top_n_activation_features": top_n_activation_features,
            "top_n_ablation_features": top_n_ablation_features,
            "top_k_images": top_k_images,
            "activation_threshold": activation_threshold,
            "run_clustering": run_clustering,
            "num_clusters": num_clusters,
            "device": str(self.device),
            "sae_hidden_dim": int(getattr(self.sae, "hidden_dim")),
            "target_layer": self.target_layer.__class__.__name__,
        }
        writer.write_activation_stats(activation_stats)
        writer.write_ablation_stats(ablation_results)
        writer.write_combined_ranking(activation_stats, ablation_results)
        writer.write_experiment_config(config)
        writer.write_clusters(clusters)
        writer.write_group_ablation_stats(group_results)
        writer.write_markdown_report(class_name, class_id, activation_stats, ablation_results, group_results)

        print(f"\nSaved results to:\n{output_dir}")
        return {
            "class_id": class_id,
            "activation_stats": activation_stats,
            "ablation_results": ablation_results,
            "clusters": clusters,
            "group_results": group_results,
            "output_dir": output_dir,
        }

    def _class_id(self, class_name: str, dataset) -> int:
        names = getattr(dataset, "classes", None) or self.class_names
        normalized = class_name.lower()
        for index, name in enumerate(names):
            if str(name).lower() == normalized:
                return index
        raise ValueError(f"Class '{class_name}' was not found. Available examples: {list(names)[:20]}")

    def _resolve_device(self, device: str) -> torch.device:
        if device == "cuda" and not torch.cuda.is_available():
            print("WARNING: CUDA was requested but is not available. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device(device)
