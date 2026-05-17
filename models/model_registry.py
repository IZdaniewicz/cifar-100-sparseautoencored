from models.resnet18_model import Resnet18
from models.config import RESNET18_CIFAR100_STATE_DICT


class ModelRegistry():
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.resnet18 = self._get_resnet18_for_cifar100()

    def _get_resnet18_for_cifar100(self):
        return Resnet18(100, RESNET18_CIFAR100_STATE_DICT, self.device)
