import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = datasets.CIFAR100(
        root="./data",
        train=True,
        download=True,
        transform=transform_train
    )

    test_dataset = datasets.CIFAR100(
        root="./data",
        train=False,
        download=True,
        transform=transform_test
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = torch.hub.load(
        "pytorch/vision",
        "resnet18",
        weights=None
    )
    

    model.fc = nn.Linear(model.fc.in_features, 100)

    state_dict = torch.load(
        "checkpoint-epoch2-state_dict.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model = model.to(device)

    # model = torch.hub.load(
    #     "pytorch/vision",
    #     "resnet18",
    #     weights="ResNet18_Weights.DEFAULT"
    # )

    # model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    epochs = 5

    scaler = torch.amp.GradScaler("cuda")
    for epoch in range(epochs):
        model.train()

        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        print(
            f"Epoch {epoch + 1}/{epochs} | "
        )
        model.eval()
        correct = 0
        total = 0

        with torch.inference_mode():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast("cuda"):
                    outputs = model(images)

                preds = outputs.argmax(dim=1)

                correct += preds.eq(labels).sum().item()
                total += labels.size(0)

        test_acc = correct / total
        print(f"Test accuracy: {test_acc:.4f}")

        torch.save(model.state_dict(), f"./checkpoint-epoch-{epoch + 1}-state_dict.pth")
    
if __name__ == "__main__":
    main()