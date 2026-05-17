from __future__ import annotations

import argparse
from pathlib import Path

import torch

from models import ModelRegistry
from utils import create_cifar100_loaders
from xai import SparseAutoencoder
from xai.sae_analysis import SAEFeatureAnalyzer


def parse_args() -> argparse.Namespace:
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Analyze class-specific SAE features on ResNet-18 + CIFAR-100.")
    parser.add_argument("--class-name", default="bee", help="CIFAR-100 class name to analyze.")
    parser.add_argument("--sae-path", default="./sae_resnet18_layer3.pth", help="Path to trained SAE checkpoint.")
    parser.add_argument("--output-root", default="./xai_results", help="Root directory for visualizations and reports.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--top-n-activation-features", type=int, default=50)
    parser.add_argument("--top-n-ablation-features", type=int, default=20)
    parser.add_argument("--top-k-images", type=int, default=10)
    parser.add_argument("--activation-threshold", type=float, default=1e-3)
    parser.add_argument("--device", default=default_device, help="cuda or cpu. Falls back to CPU if CUDA is unavailable.")
    parser.add_argument("--num-clusters", type=int, default=8)
    parser.add_argument("--no-clustering", action="store_true", help="Disable feature clustering and group ablation.")
    return parser.parse_args()


def resolve_device(device: str) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA was requested but is not available. Falling back to CPU.")
        return "cpu"
    return device


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    train_loader, test_loader, train_dataset, test_dataset = create_cifar100_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model_registry = ModelRegistry(device=device)
    model = model_registry.resnet18.model.to(device).eval()

    sae = SparseAutoencoder(input_dim=256, hidden_dim=1024)
    sae_path = Path(args.sae_path)
    if not sae_path.exists():
        raise FileNotFoundError(f"SAE checkpoint was not found: {sae_path}")
    sae.load_state_dict(torch.load(sae_path, weights_only=True, map_location=device))
    sae = sae.to(device).eval()

    class_names = getattr(test_dataset, "classes", None)
    if class_names is None:
        raise ValueError("The CIFAR-100 test dataset does not expose a `.classes` attribute.")

    analyzer = SAEFeatureAnalyzer(
        model=model,
        sae=sae,
        target_layer=model.layer3,
        class_names=list(class_names),
        device=device,
        output_root=args.output_root,
    )
    analyzer.analyze_class(
        class_name=args.class_name,
        loader=test_loader,
        dataset=test_dataset,
        top_n_activation_features=args.top_n_activation_features,
        top_n_ablation_features=args.top_n_ablation_features,
        top_k_images=args.top_k_images,
        activation_threshold=args.activation_threshold,
        run_clustering=not args.no_clustering,
        num_clusters=args.num_clusters,
    )


if __name__ == "__main__":
    main()
