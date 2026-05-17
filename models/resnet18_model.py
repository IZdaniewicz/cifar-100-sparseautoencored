import os

import torch
from torch import nn as nn
from torch.utils.data import DataLoader
from torchvision import models

class Resnet18(nn.Module):
    def __init__(self,
                 num_classes,
                 pre_trained_state_dict: str = None,
                 device = "cuda"):
        super().__init__()
        if device == "cuda" and not torch.cuda.is_available():
            print("WARNING: CUDA was requested for Resnet18 but is not available. Falling back to CPU.")
            device = "cpu"
        self.device = device

        self.model = None 
        if(pre_trained_state_dict is None or not os.path.exists(str(pre_trained_state_dict))):
            if pre_trained_state_dict is not None:
                print(f"WARNING: ResNet checkpoint was not found: {pre_trained_state_dict}. Initializing random weights.")
            weights = None
            self.model = models.resnet18(weights=weights)
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        else:
            self.model = models.resnet18(weights = None)
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
            state_dict = torch.load(
                pre_trained_state_dict,
                map_location=device,
                weights_only=True
            )
            self.model.load_state_dict(state_dict)
        self.model = self.model.to(device)
        self.model.eval()

    def forward(self, x):
        return self.model(x)
    
    def train_model(self,
            num_epochs:int,
            train_loader: DataLoader,
            test_loader: DataLoader,
            save_model_dir_path = None):
        if(train_loader is None):
            raise ValueError("Train loader cannot be null")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        scaler = torch.amp.GradScaler("cuda")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)

        
        for epoch in range(num_epochs):
            self.model.train()

            correct = 0
            total = 0
            for images, labels in train_loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda"):
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
            )
            self.model.eval()
            correct = 0
            total = 0
            if(test_loader is not None):
                with torch.inference_mode():
                    for images, labels in test_loader:
                        images = images.to(self.device, non_blocking=True)
                        labels = labels.to(self.device, non_blocking=True)

                        with torch.amp.autocast("cuda"):
                            outputs = self.model(images)

                        preds = outputs.argmax(dim=1)

                        correct += preds.eq(labels).sum().item()
                        total += labels.size(0)

                test_acc = correct / total
                print(f"Test accuracy: {test_acc:.4f}")
            if(save_model_dir_path is not None):
                torch.save(self.model.state_dict(),save_model_dir_path + f"/resnet18checkpoint-{epoch}.pth" )
            
            

            

            
