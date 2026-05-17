from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Sequence

from .feature_ablation import FeatureAblationResult, FeatureGroupAblationResult
from .feature_clustering import FeatureCluster
from .feature_importance import FeatureActivationStats


class ReportWriter:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.reports_dir = self.output_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def write_activation_stats(self, stats: Sequence[FeatureActivationStats]) -> Path:
        return self._write_dataclass_csv(self.reports_dir / "activation_ranking.csv", stats)

    def write_ablation_stats(self, results: Sequence[FeatureAblationResult]) -> Path:
        return self._write_dataclass_csv(self.reports_dir / "ablation_ranking.csv", results)

    def write_group_ablation_stats(self, results: Sequence[FeatureGroupAblationResult]) -> Path:
        return self._write_dataclass_csv(self.reports_dir / "group_ablation_ranking.csv", results)

    def write_clusters(self, clusters: Sequence[FeatureCluster]) -> Path:
        path = self.reports_dir / "clusters.json"
        with path.open("w", encoding="utf-8") as file:
            json.dump([asdict(cluster) for cluster in clusters], file, indent=2, ensure_ascii=False)
        return path

    def write_experiment_config(self, config: dict[str, Any]) -> Path:
        path = self.reports_dir / "experiment_config.json"
        with path.open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=2, ensure_ascii=False)
        return path

    def write_combined_ranking(
        self,
        activation_stats: Sequence[FeatureActivationStats],
        ablation_results: Sequence[FeatureAblationResult],
    ) -> Path:
        activation_by_feature = {item.feature_id: item for item in activation_stats}
        ablation_by_feature = {item.feature_id: item for item in ablation_results}
        feature_ids = sorted(set(activation_by_feature) | set(ablation_by_feature))
        activation_values = [activation_by_feature[fid].score if fid in activation_by_feature else 0.0 for fid in feature_ids]
        selectivity_values = [activation_by_feature[fid].selectivity or 0.0 if fid in activation_by_feature else 0.0 for fid in feature_ids]
        ablation_values = [ablation_by_feature[fid].mean_delta_logit if fid in ablation_by_feature else 0.0 for fid in feature_ids]
        flip_values = [ablation_by_feature[fid].prediction_flip_rate if fid in ablation_by_feature else 0.0 for fid in feature_ids]

        rows = []
        for idx, feature_id in enumerate(feature_ids):
            activation = activation_by_feature.get(feature_id)
            ablation = ablation_by_feature.get(feature_id)
            combined_score = (
                self._minmax_value(activation_values[idx], activation_values)
                + self._minmax_value(selectivity_values[idx], selectivity_values)
                + self._minmax_value(ablation_values[idx], ablation_values)
                + self._minmax_value(flip_values[idx], flip_values)
            )
            rows.append(
                {
                    "feature_id": feature_id,
                    "class_id": activation.class_id if activation else ablation.class_id if ablation else None,
                    "frequency": activation.frequency if activation else 0.0,
                    "mean_max_activation": activation.mean_max_activation if activation else 0.0,
                    "activation_score": activation.score if activation else 0.0,
                    "selectivity": activation.selectivity if activation else None,
                    "mean_delta_logit": ablation.mean_delta_logit if ablation else 0.0,
                    "mean_delta_probability": ablation.mean_delta_probability if ablation else 0.0,
                    "prediction_flip_rate": ablation.prediction_flip_rate if ablation else 0.0,
                    "reconstruction_delta_logit": ablation.reconstruction_delta_logit if ablation else 0.0,
                    "combined_score": combined_score,
                }
            )
        rows.sort(key=lambda item: item["combined_score"], reverse=True)
        return self._write_dict_csv(self.reports_dir / "combined_ranking.csv", rows)

    def write_markdown_report(
        self,
        class_name: str,
        class_id: int,
        activation_stats: Sequence[FeatureActivationStats],
        ablation_results: Sequence[FeatureAblationResult],
        group_results: Sequence[FeatureGroupAblationResult] | None = None,
    ) -> Path:
        path = self.reports_dir / "report.md"
        lines = [
            f"# SAE feature analysis for `{class_name}` (class id={class_id})",
            "",
            "## Top activation features",
            "",
            "| feature | frequency | mean max | activation score | selectivity |",
            "|---:|---:|---:|---:|---:|",
        ]
        for item in activation_stats[:20]:
            lines.append(
                f"| {item.feature_id} | {item.frequency:.4f} | {item.mean_max_activation:.4f} | "
                f"{item.score:.4f} | {0.0 if item.selectivity is None else item.selectivity:.4f} |"
            )
        lines += ["", "## Top causal ablation features", "", "| feature | delta logit | delta prob | flip rate | recon delta logit |", "|---:|---:|---:|---:|---:|"]
        for item in ablation_results[:20]:
            lines.append(
                f"| {item.feature_id} | {item.mean_delta_logit:.4f} | {item.mean_delta_probability:.4f} | "
                f"{item.prediction_flip_rate:.4f} | {item.reconstruction_delta_logit:.4f} |"
            )
        if group_results:
            lines += ["", "## Top feature groups", "", "| group | size | features | delta logit | flip rate |", "|---:|---:|:---|---:|---:|"]
            for item in group_results[:20]:
                lines.append(
                    f"| {item.group_id} | {len(item.feature_ids)} | {item.feature_ids} | "
                    f"{item.mean_delta_logit:.4f} | {item.prediction_flip_rate:.4f} |"
                )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _write_dataclass_csv(self, path: Path, rows: Sequence[Any]) -> Path:
        dict_rows = [asdict(row) if is_dataclass(row) else dict(row) for row in rows]
        return self._write_dict_csv(path, dict_rows)

    def _write_dict_csv(self, path: Path, rows: Sequence[dict[str, Any]]) -> Path:
        if not rows:
            path.write_text("", encoding="utf-8")
            return path
        fieldnames = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _minmax_value(self, value: float, values: Sequence[float]) -> float:
        if not values:
            return 0.0
        min_value = min(values)
        max_value = max(values)
        if max_value == min_value:
            return 0.0
        return (value - min_value) / (max_value - min_value)
