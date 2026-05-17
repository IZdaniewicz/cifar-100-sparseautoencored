import torch
from torch import nn
from torch.utils.data import DataLoader

class SparseAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        normalize_decoder: bool = True,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.normalize_decoder = normalize_decoder

        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity="relu")
        nn.init.zeros_(self.encoder.bias)

        nn.init.kaiming_uniform_(self.decoder.weight, nonlinearity="linear")
        nn.init.zeros_(self.decoder.bias)

    def forward(self, x: torch.Tensor):
        z = torch.relu(self.encoder(x))
        x_hat = self.decoder(z)
        return x_hat, z

    def loss(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        z: torch.Tensor,
        l1_lambda: float = 1e-3,
    ):
        reconstruction_loss = torch.mean((x_hat - x) ** 2)
        sparsity_loss = torch.mean(torch.abs(z))

        total_loss = reconstruction_loss + l1_lambda * sparsity_loss

        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "sparsity_loss": sparsity_loss,
        }

    def train_model(
        self,
        resnet_model: nn.Module,
        target_layer: nn.Module,
        train_loader,
        test_loader=None,
        num_epochs: int = 10,
        lr: float = 1e-2,
        l1_lambda: float = 3e-3,
        max_samples_per_batch: int = 8192,
        device: str = "cuda",
    ):
        self.to(device)

        resnet_model.eval()
        self.train()

        optimizer = torch.optim.AdamW(self.parameters(), lr=lr,weight_decay=0.0)

        saved_activation = {}

        def hook_fn(module, input, output):
            saved_activation["acts"] = output

        hook = target_layer.register_forward_hook(hook_fn)

        try:
            for epoch in range(num_epochs):
                self.train()

                total_loss = 0.0
                total_reconstruction = 0.0
                total_sparsity = 0.0
                total_active_ratio = 0.0
                total_active_ratio_1e2 = 0.0
                total_active_ratio_1e3 = 0.0
                total_relative_mse = 0.0
                batches = 0


                for images, labels in train_loader:
                    images = images.to(device, non_blocking=True)

                    with torch.no_grad():
                        _ = resnet_model(images)
                        acts = saved_activation["acts"]  # [B, C, H, W]

                    # [B, C, H, W] -> [B * H * W, C]
                    x = acts.permute(0, 2, 3, 1).reshape(-1, acts.shape[1])

                    # if x.shape[0] > max_samples_per_batch:
                    #     indices = torch.randperm(x.shape[0], device=device)[:max_samples_per_batch]
                    #     x = x[indices]
                    # activation_mean = x.mean(dim=0, keepdim=True)
                    # x = x - activation_mean
                    x_hat, z = self(x)
                    current_l1_lambda = l1_lambda 
                    losses = self.loss(
                        x=x,
                        x_hat=x_hat,
                        z=z,
                        l1_lambda=current_l1_lambda,
                    )

                    with torch.no_grad():
                        baseline_mse = self._reconstruction_baseline_mse(x)
                        relative_mse = losses["reconstruction_loss"] / baseline_mse.clamp_min(1e-8)
                        active_ratio = (z > 0).float().mean()
                        active_ratio_1e3 = (z > 1e-3).float().mean()
                        active_ratio_1e2 = (z > 1e-2).float().mean()

                    loss = losses["loss"]

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    self.normalize_decoder_weights()


                    

                    total_loss += losses["loss"].item()
                    total_reconstruction += losses["reconstruction_loss"].item()
                    total_sparsity += losses["sparsity_loss"].item()
                    total_active_ratio += active_ratio.item()
                    total_active_ratio_1e2 += active_ratio_1e2.item()
                    total_active_ratio_1e3 += active_ratio_1e3.item()
                    total_relative_mse += relative_mse.item()
                    batches += 1

                print(
                    f"lamda {current_l1_lambda} | "
                    f"Epoch {epoch + 1}/{num_epochs} | "
                    f"train_loss={total_loss / batches:.6f} | "
                    f"train_recon={total_reconstruction / batches:.6f} \n"
                    f"           | "
                    f"train_relative_mse={total_relative_mse / batches:.4f} | "
                    f"train_sparsity={total_sparsity / batches:.6f} | "
                    f"train_active_ratio={total_active_ratio / batches:.4f} | "
                    f"train_active_ratio_1e-2={total_active_ratio_1e2 / batches:.4f} | "
                    f"train_active_ratio_1e-3={total_active_ratio_1e3 / batches:.4f}"
                )

                if test_loader is not None:
                    metrics = self.evaluate_model(
                        resnet_model=resnet_model,
                        target_layer=target_layer,
                        test_loader=test_loader,
                        l1_lambda=current_l1_lambda,
                        max_samples_per_batch=max_samples_per_batch,
                        device=device,
                        hook_already_registered=True,
                        saved_activation=saved_activation,
                    )

                    print(
                        f"test        | "
                        f"test_loss={metrics['loss']:.6f} | "
                        f"test_recon={metrics['reconstruction_loss']:.6f} | "
                        f"test_relative_mse={metrics['relative_mse']:.4f}  \n"
                        f"           | "
                        f"test_sparsity={metrics['sparsity_loss']:.6f} | "
                        f"test_active_ratio={metrics['active_ratio']:.4f} |"
                        f"test_active_ratio_1e-2={metrics['active_ratio_1e2']:.4f} | "
                        f"test_active_ratio_1e-3={metrics['active_ratio_1e3']:.4f}\n"
                    )
        finally:
            hook.remove()

    @torch.no_grad()
    def evaluate_model(
        self,
        resnet_model: nn.Module,
        target_layer: nn.Module,
        test_loader,
        l1_lambda: float = 3e-3,
        max_samples_per_batch: int = 8192,
        device: str = "cuda",
        hook_already_registered: bool = False,
        saved_activation=None
    ):
        self.to(device)

        resnet_model.eval()
        self.eval()

        if saved_activation is None:
            saved_activation = {}

        hook = None

        if not hook_already_registered:
            def hook_fn(module, input, output):
                saved_activation["acts"] = output

            hook = target_layer.register_forward_hook(hook_fn)

        total_loss = 0.0
        total_reconstruction = 0.0
        total_sparsity = 0.0
        total_active_ratio = 0.0
        total_active_ratio_1e2 = 0.0
        total_active_ratio_1e3 = 0.0
        total_relative_mse = 0.0
        batches = 0

        try:
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)

                _ = resnet_model(images)
                acts = saved_activation["acts"]  # [B, C, H, W]

                x = acts.permute(0, 2, 3, 1).reshape(-1, acts.shape[1])
                # activation_mean = x.mean(dim=0, keepdim=True)
                # x = x - activation_mean

                # if x.shape[0] > max_samples_per_batch:
                #     indices = torch.randperm(x.shape[0], device=device)[:max_samples_per_batch]
                #     x = x[indices]

                x_hat, z = self(x)

                losses = self.loss(
                    x=x,
                    x_hat=x_hat,
                    z=z,
                    l1_lambda=l1_lambda,
                )

                baseline_mse = self._reconstruction_baseline_mse(x)
                relative_mse = losses["reconstruction_loss"] / baseline_mse.clamp_min(1e-8)
                active_ratio = (z > 0).float().mean()
                active_ratio_1e3 = (z > 1e-3).float().mean()
                active_ratio_1e2 = (z > 1e-2).float().mean()

                total_loss += losses["loss"].item()
                total_reconstruction += losses["reconstruction_loss"].item()
                total_sparsity += losses["sparsity_loss"].item()
                total_active_ratio += active_ratio.item()
                total_active_ratio_1e2 += active_ratio_1e2.item()
                total_active_ratio_1e3 += active_ratio_1e3.item()
                total_relative_mse += relative_mse.item()
                batches += 1

        finally:
            if hook is not None:
                hook.remove()

        return {
            "loss": total_loss / batches,
            "reconstruction_loss": total_reconstruction / batches,
            "sparsity_loss": total_sparsity / batches,
            "active_ratio": total_active_ratio / batches,
            "active_ratio_1e2": total_active_ratio_1e2 / batches,
            "active_ratio_1e3": total_active_ratio_1e3 / batches,
            "relative_mse": total_relative_mse / batches,
        }

    @torch.no_grad()
    def normalize_decoder_weights(self):
        if not self.normalize_decoder:
            return

        weight = self.decoder.weight.data  # [input_dim, hidden_dim]
        norms = weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.data = weight / norms

    @torch.no_grad()
    def _reconstruction_baseline_mse(self, x):
        mean_x = x.mean(dim=0, keepdim=True)
        baseline_x_hat = mean_x.expand_as(x)
        baseline_mse = torch.mean((baseline_x_hat - x) ** 2)
        return baseline_mse
    @torch.no_grad()
    def collect_top_features(
        self,
        resnet_model: nn.Module,
        target_layer: nn.Module,
        loader: DataLoader,
        feature_id: int,
        top_k: int = 20,
        device: str = "cuda",
    ):
        self.eval()
        resnet_model.eval()

        saved_activation = {}

        def hook_fn(module, input, output):
            saved_activation["acts"] = output

        hook = target_layer.register_forward_hook(hook_fn)

        top_values = []
        top_infos = []

        global_image_idx = 0

        try:
            for images, labels in loader:
                images = images.to(device)

                _ = resnet_model(images)
                acts = saved_activation["acts"]  # [B, C, H, W]

                B, C, H, W = acts.shape

                x = acts.permute(0, 2, 3, 1).reshape(-1, C)

                x_hat, z = self(x)

                feature_values = z[:, feature_id]  # [B*H*W]

                values, indices = torch.topk(
                    feature_values,
                    k=min(top_k, feature_values.numel())
                )

                for value, idx in zip(values.cpu(), indices.cpu()):
                    idx = idx.item()

                    b = idx // (H * W)
                    spatial = idx % (H * W)
                    h = spatial // W
                    w = spatial % W

                    top_values.append(value.item())
                    top_infos.append({
                        "image_index": global_image_idx + b,
                        "label": labels[b].item(),
                        "h": h,
                        "w": w,
                        "activation": value.item(),
                    })

                global_image_idx += B

        finally:
            hook.remove()

        sorted_items = sorted(
            zip(top_values, top_infos),
            key=lambda x: x[0],
            reverse=True
        )

        return sorted_items[:top_k]
    @torch.no_grad()
    def get_feature_map_for_image(
        self,
        resnet_model,
        target_layer,
        image,
        feature_id: int,
        device: str = "cuda",
    ):
        self.eval()
        resnet_model.eval()

        saved_activation = {}

        def hook_fn(module, input, output):
            saved_activation["acts"] = output

        hook = target_layer.register_forward_hook(hook_fn)

        try:
            image = image.unsqueeze(0).to(device)

            _ = resnet_model(image)
            acts = saved_activation["acts"]  # [1, C, H, W]

            B, C, H, W = acts.shape

            x = acts.permute(0, 2, 3, 1).reshape(-1, C)

            _, z = self(x)

            feature_map = z[:, feature_id].reshape(H, W)

            return feature_map.cpu()

        finally:
            hook.remove()