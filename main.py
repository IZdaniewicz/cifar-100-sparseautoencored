import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from models import ModelRegistry
from utils import create_cifar100_loaders
from xai import SparseAutoencoder

import warnings

warnings.filterwarnings("ignore", message=r".*align should be passed.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)


CIFAR100_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
CIFAR100_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def denormalize_image(image: torch.Tensor) -> torch.Tensor:
    """
    image: [3, H, W], normalized ImageNet style
    return: [3, H, W] in [0, 1]
    """
    image = image.cpu()
    image = image * CIFAR100_STD + CIFAR100_MEAN
    image = image.clamp(0, 1)
    return image


def tensor_to_numpy_image(image: torch.Tensor) -> np.ndarray:
    """
    [3, H, W] -> [H, W, 3]
    """
    image = denormalize_image(image)
    return image.permute(1, 2, 0).numpy()


@torch.no_grad()
def get_cifar100_class_id(dataset, class_name: str) -> int:
    """
    CIFAR100 dataset ma dataset.classes.
    """
    class_name = class_name.lower()

    for idx, name in enumerate(dataset.classes):
        if name.lower() == class_name:
            return idx

    raise ValueError(
        f"Nie znaleziono klasy '{class_name}'. Dostępne klasy przykładowo: "
        f"{dataset.classes[:20]}"
    )


@torch.no_grad()
def find_frequent_features_for_class(
    sae: SparseAutoencoder,
    resnet_model: torch.nn.Module,
    target_layer: torch.nn.Module,
    loader,
    target_class_id: int,
    top_n_features: int = 10,
    activation_threshold: float = 1e-3,
    device: str = "cuda",
):
    """
    Szuka feature'ów SAE często aktywowanych dla danej klasy.

    Dla każdego obrazu:
    - bierzemy aktywacje warstwy ResNeta [B, C, H, W]
    - przepuszczamy przez SAE
    - dostajemy z [B, H, W, hidden_dim]
    - dla każdego feature'a bierzemy max po H,W
    - sprawdzamy, jak często feature ma max > threshold dla wybranej klasy

    Zwraca listę:
    [
        {
            "feature_id": int,
            "frequency": float,
            "mean_max_activation": float,
            "score": float
        },
        ...
    ]
    """

    sae.eval()
    resnet_model.eval()

    saved_activation = {}

    def hook_fn(module, input, output):
        saved_activation["acts"] = output

    hook = target_layer.register_forward_hook(hook_fn)

    hidden_dim = sae.hidden_dim

    active_counts = torch.zeros(hidden_dim, device=device)
    activation_sums = torch.zeros(hidden_dim, device=device)
    total_images_for_class = 0

    try:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            class_mask = labels == target_class_id

            if class_mask.sum().item() == 0:
                continue

            _ = resnet_model(images)

            acts = saved_activation["acts"]  # [B, C, H, W]
            B, C, H, W = acts.shape

            x = acts.permute(0, 2, 3, 1).reshape(-1, C)  # [B*H*W, C]

            _, z = sae(x)  # [B*H*W, hidden_dim]

            z = z.reshape(B, H, W, hidden_dim)  # [B, H, W, hidden_dim]

            # Dla każdego obrazu i każdego feature'a: max aktywacja po przestrzeni H,W
            image_feature_max = z.amax(dim=(1, 2))  # [B, hidden_dim]

            selected = image_feature_max[class_mask]  # [N_class, hidden_dim]

            active_counts += (selected > activation_threshold).float().sum(dim=0)
            activation_sums += selected.sum(dim=0)
            total_images_for_class += selected.shape[0]

    finally:
        hook.remove()

    if total_images_for_class == 0:
        raise ValueError(f"Brak obrazów dla klasy id={target_class_id} w loaderze.")

    frequency = active_counts / total_images_for_class
    mean_max_activation = activation_sums / total_images_for_class

    score = frequency * mean_max_activation

    values, indices = torch.topk(score, k=top_n_features)

    result = []

    for value, feature_id in zip(values.cpu(), indices.cpu()):
        feature_id = feature_id.item()

        result.append({
            "feature_id": feature_id,
            "frequency": frequency[feature_id].item(),
            "mean_max_activation": mean_max_activation[feature_id].item(),
            "score": value.item(),
        })

    return result


@torch.no_grad()
def collect_top_images_for_feature_and_class(
    sae: SparseAutoencoder,
    resnet_model: torch.nn.Module,
    target_layer: torch.nn.Module,
    loader,
    target_class_id: int,
    feature_id: int,
    top_k: int = 10,
    device: str = "cuda",
):
    """
    Zbiera top_k obrazków z danej klasy, które najmocniej aktywują dany feature.

    Zwraca listę elementów:
    {
        "image": Tensor [3, H, W],
        "label": int,
        "activation": float,
        "feature_map": Tensor [h, w]
    }
    """

    sae.eval()
    resnet_model.eval()

    saved_activation = {}

    def hook_fn(module, input, output):
        saved_activation["acts"] = output

    hook = target_layer.register_forward_hook(hook_fn)

    candidates = []

    try:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            class_mask = labels == target_class_id

            if class_mask.sum().item() == 0:
                continue

            _ = resnet_model(images)

            acts = saved_activation["acts"]  # [B, C, H, W]
            B, C, H, W = acts.shape

            x = acts.permute(0, 2, 3, 1).reshape(-1, C)

            _, z = sae(x)

            z = z.reshape(B, H, W, sae.hidden_dim)

            feature_maps = z[:, :, :, feature_id]  # [B, H, W]

            # max aktywacja feature'a w obrazie
            image_scores = feature_maps.amax(dim=(1, 2))  # [B]

            selected_indices = torch.where(class_mask)[0]

            for b in selected_indices:
                candidates.append({
                    "image": images[b].detach().cpu(),
                    "label": labels[b].item(),
                    "activation": image_scores[b].item(),
                    "feature_map": feature_maps[b].detach().cpu(),
                })

    finally:
        hook.remove()

    candidates = sorted(
        candidates,
        key=lambda item: item["activation"],
        reverse=True
    )

    return candidates[:top_k]


def save_feature_visualizations(
    items,
    feature_id: int,
    class_name: str,
    output_root: str = "./features",
):
    """
    Zapisuje:
    - oryginalny obrazek
    - heatmapę
    - overlay image + heatmap
    """

    feature_dir = os.path.join(output_root, f"feature-{feature_id}")
    os.makedirs(feature_dir, exist_ok=True)

    for rank, item in enumerate(items, start=1):
        image_tensor = item["image"]
        feature_map = item["feature_map"]
        activation = item["activation"]

        image_np = tensor_to_numpy_image(image_tensor)

        image_h, image_w = image_np.shape[:2]

        heatmap = feature_map.unsqueeze(0).unsqueeze(0)  # [1, 1, h, w]
        heatmap = F.interpolate(
            heatmap,
            size=(image_h, image_w),
            mode="bilinear",
            align_corners=False,
        )
        heatmap = heatmap.squeeze().numpy()

        # normalizacja heatmapy do [0, 1]
        heatmap_min = heatmap.min()
        heatmap_max = heatmap.max()

        if heatmap_max > heatmap_min:
            heatmap_norm = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)
        else:
            heatmap_norm = np.zeros_like(heatmap)

        # 1. sam obrazek
        plt.figure(figsize=(4, 4))
        plt.imshow(image_np)
        plt.axis("off")
        plt.title(f"{class_name} | feature {feature_id} | act={activation:.4f}")
        plt.tight_layout()
        plt.savefig(
            os.path.join(feature_dir, f"{rank:02d}_image.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        # 2. sama heatmapa
        plt.figure(figsize=(4, 4))
        plt.imshow(heatmap_norm, cmap="jet")
        plt.axis("off")
        plt.title(f"Heatmap | feature {feature_id} | act={activation:.4f}")
        plt.tight_layout()
        plt.savefig(
            os.path.join(feature_dir, f"{rank:02d}_heatmap.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        # 3. overlay
        plt.figure(figsize=(4, 4))
        plt.imshow(image_np)
        plt.imshow(heatmap_norm, cmap="jet", alpha=0.45)
        plt.axis("off")
        plt.title(f"{class_name} | feature {feature_id} | act={activation:.4f}")
        plt.tight_layout()
        plt.savefig(
            os.path.join(feature_dir, f"{rank:02d}_overlay.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_registry = ModelRegistry()

    train_loader, test_loader, train_dataset, test_dataset = create_cifar100_loaders(
        batch_size=128,
        num_workers=4,
    )

    model = model_registry.resnet18.model
    model = model.to(device)
    model.eval()

    sae = SparseAutoencoder(
        input_dim=256,
        hidden_dim=1024,
    )

    sae.load_state_dict(
        torch.load(
            "./sae_resnet18_layer3.pth",
            weights_only=True,
            map_location=device,
        )
    )

    sae = sae.to(device)
    sae.eval()

    target_layer = model.layer3

    # ============================================================
    # TUTAJ ZMIENIASZ KLASĘ
    # ============================================================

    target_class_name = "bee"
    target_class_id = get_cifar100_class_id(test_dataset, target_class_name)

    print(f"Target class: {target_class_name} | id={target_class_id}")

    # Ile feature'ów chcesz znaleźć
    top_n_features = 8

    # Ile obrazków na feature zapisać
    top_k_images = 10

    # Próg aktywacji. Jak feature na obrazie ma max > threshold,
    # liczymy go jako aktywny dla tego obrazu.
    activation_threshold = 1e-3

    frequent_features = find_frequent_features_for_class(
        sae=sae,
        resnet_model=model,
        target_layer=target_layer,
        loader=test_loader,
        target_class_id=target_class_id,
        top_n_features=top_n_features,
        activation_threshold=activation_threshold,
        device=device,
    )

    print("\nNajczęściej / najmocniej aktywowane feature'y:")
    for item in frequent_features:
        print(
            f"feature={item['feature_id']:4d} | "
            f"freq={item['frequency']:.4f} | "
            f"mean_max={item['mean_max_activation']:.4f} | "
            f"score={item['score']:.4f}"
        )

    os.makedirs("./features", exist_ok=True)

    for item in frequent_features:
        feature_id = item["feature_id"]

        print(f"\nZbieram top obrazy dla feature {feature_id}...")

        top_items = collect_top_images_for_feature_and_class(
            sae=sae,
            resnet_model=model,
            target_layer=target_layer,
            loader=test_loader,
            target_class_id=target_class_id,
            feature_id=feature_id,
            top_k=top_k_images,
            device=device,
        )

        save_feature_visualizations(
            items=top_items,
            feature_id=feature_id,
            class_name=target_class_name,
            output_root="./features",
        )

        print(f"Zapisano: ./features/feature-{feature_id}")

    print("\nGotowe.")


if __name__ == "__main__":
    main()