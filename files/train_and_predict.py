#!/usr/bin/env python3
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


class DogDataset(Dataset):
    def __init__(self, image_ids, image_dir: Path, labels=None, transform=None):
        self.image_ids = list(image_ids)
        self.image_dir = Path(image_dir)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_path = self.image_dir / f"{image_id}.jpg"
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        if self.labels is None:
            return image, image_id
        return image, self.labels[idx]


def build_model(num_classes: int):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    try:
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        mean = weights.meta.get("mean", mean)
        std = weights.meta.get("std", std)
        print("Loaded pretrained ImageNet weights for ResNet18.")
    except Exception as exc:  # pragma: no cover - fallback path
        print(f"Could not load pretrained weights, training from scratch: {exc}")
        model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model, mean, std


def run_epoch(model, loader, criterion, optimizer=None, scaler=None, device="cuda"):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0

    context = torch.enable_grad if is_train else torch.no_grad

    with context():
        for images, targets in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=device.startswith("cuda")):
                outputs = model(images)
                loss = criterion(outputs, targets)

            if is_train and scaler is not None and device.startswith("cuda"):
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            elif is_train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            running_correct += (preds == targets).sum().item()
            total += images.size(0)

    avg_loss = running_loss / total
    avg_acc = running_correct / total
    return avg_loss, avg_acc


def predict(model, loader, device="cuda"):
    model.eval()
    all_probs = []
    all_ids = []
    with torch.no_grad():
        for images, image_ids in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            with autocast(enabled=device.startswith("cuda")):
                outputs = model(images)
                probs = outputs.softmax(dim=1)
            all_probs.append(probs.cpu())
            all_ids.extend(image_ids)
    probs = torch.cat(all_probs, dim=0).numpy()
    return all_ids, probs


def main():
    data_dir = Path("/home/data/dog-breed-identification/prepared/public")
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    labels_path = data_dir / "labels.csv"
    sample_path = data_dir / "sample_submission.csv"
    submission_path = Path("/home/submission/submission.csv")
    submission_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    df = pd.read_csv(labels_path)
    sample_df = pd.read_csv(sample_path)
    class_names = sample_df.columns[1:].tolist()
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
    df["label"] = df["breed"].map(class_to_idx)

    train_df, val_df = train_test_split(
        df,
        test_size=0.1,
        random_state=42,
        stratify=df["label"],
    )
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

    model, mean, std = build_model(num_classes=len(class_names))
    model.to(device)

    image_size = 224
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_dataset = DogDataset(train_df["id"].values, train_dir, train_df["label"].values, transform=train_tfms)
    val_dataset = DogDataset(val_df["id"].values, train_dir, val_df["label"].values, transform=eval_tfms)
    test_dataset = DogDataset(sample_df["id"].values, test_dir, labels=None, transform=eval_tfms)

    batch_size = 32
    num_workers = 4
    pin_memory = device.startswith("cuda")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = GradScaler(enabled=device.startswith("cuda"))

    epochs = 5
    best_state = None
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None, scaler=None, device=device)
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            print("  -> New best model saved.")

    if best_state is not None:
        model.load_state_dict(best_state)

    print("Generating predictions for submission...")
    test_ids, test_probs = predict(model, test_loader, device=device)
    submission = pd.DataFrame(test_probs, columns=class_names)
    submission.insert(0, "id", test_ids)

    submission = submission.merge(sample_df[["id"]], on="id", how="right")
    submission.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")


if __name__ == "__main__":
    main()
