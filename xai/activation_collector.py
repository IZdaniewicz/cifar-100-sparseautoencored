import torch

class ActivationCollector:
    def __init__(self, model, layer):
        self.model = model
        self.layer = layer
        self.activations = []
        self.hook = self.layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        # output: [B, C, H, W]
        self.activations.append(output.detach().cpu())

    def clear(self):
        self.activations.clear()

    def remove(self):
        self.hook.remove()

