import argparse
import io
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


@dataclass
class TrainConfig:
    train_dir: str
    val_dir: str
    test_dir: str
    output_dir: str
    epochs: int
    batch_size: int
    learning_rate: float
    image_size: int
    seed: int
    device: str
    resume_from: str
    additional_epochs: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class JpegCompression:
    def __init__(self, quality_range: Tuple[int, int] = (70, 95)) -> None:
        self.quality_range = quality_range

    def __call__(self, image: Image.Image) -> Image.Image:
        quality = random.randint(*self.quality_range)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


class RandomNoise:
    def __init__(self, std_range: Tuple[float, float] = (0.01, 0.04)) -> None:
        self.std_range = std_range

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        std = random.uniform(*self.std_range)
        noise = torch.randn_like(tensor) * std
        return torch.clamp(tensor + noise, 0.0, 1.0)


SRM_KERNELS = torch.tensor(
    [
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
    ],
    dtype=torch.float32,
).unsqueeze(1)


class AddFftAndSrm:
    def __init__(self) -> None:
        self.srm_kernels = SRM_KERNELS

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        r, g, b = tensor[0], tensor[1], tensor[2]
        gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

        fft = torch.fft.fft2(gray)
        fft_shift = torch.fft.fftshift(fft)
        magnitude = torch.log1p(torch.abs(fft_shift))
        magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-6)
        fft_channel = magnitude.unsqueeze(0)

        gray_batch = gray.unsqueeze(0).unsqueeze(0)
        srm = torch.nn.functional.conv2d(gray_batch, self.srm_kernels, padding=2)
        srm = srm.squeeze(0)
        srm_mean = srm.mean(dim=(1, 2), keepdim=True)
        srm_std = srm.std(dim=(1, 2), keepdim=True)
        srm = (srm - srm_mean) / (srm_std + 1e-6)

        return torch.cat([tensor, fft_channel, srm], dim=0)


class NormalizeSevenChannels:
    def __init__(self) -> None:
        self.rgb_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.rgb_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        rgb = (tensor[:3] - self.rgb_mean) / self.rgb_std
        extra = tensor[3:]
        extra_mean = extra.mean(dim=(1, 2), keepdim=True)
        extra_std = extra.std(dim=(1, 2), keepdim=True)
        extra = (extra - extra_mean) / (extra_std + 1e-6)
        return torch.cat([rgb, extra], dim=0)


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(5),
                transforms.ColorJitter(brightness=0.12, contrast=0.12),
                transforms.RandomApply([JpegCompression()], p=0.3),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
                transforms.ToTensor(),
                transforms.RandomApply([RandomNoise()], p=0.25),
                AddFftAndSrm(),
                NormalizeSevenChannels(),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            AddFftAndSrm(),
            NormalizeSevenChannels(),
        ]
    )


def build_dataloaders(config: TrainConfig):
    train_ds = datasets.ImageFolder(config.train_dir, transform=build_transforms(config.image_size, True))
    val_ds = datasets.ImageFolder(config.val_dir, transform=build_transforms(config.image_size, False))
    test_ds = datasets.ImageFolder(config.test_dir, transform=build_transforms(config.image_size, False))

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader


def build_model(num_classes: int) -> nn.Module:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False

    if len(model.features) >= 2:
        for block in model.features[-2:]:
            for param in block.parameters():
                param.requires_grad = True

    out_features = 1 if num_classes == 2 else num_classes
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, out_features)
    model = adapt_first_conv(model, in_channels=7)
    return model


def adapt_first_conv(model: nn.Module, in_channels: int) -> nn.Module:
    first_conv = model.features[0][0]
    if first_conv.in_channels == in_channels:
        return model

    new_conv = nn.Conv2d(
        in_channels,
        first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        bias=first_conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :3] = first_conv.weight
        if in_channels > 3:
            extra = first_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight[:, 3:] = extra.repeat(1, in_channels - 3, 1, 1)
        if first_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(first_conv.bias)

    model.features[0][0] = new_conv
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        labels_float = labels.float().unsqueeze(1)
        loss = criterion(outputs, labels_float)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).long().squeeze(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            labels_float = labels.float().unsqueeze(1)
            loss = criterion(outputs, labels_float)

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).long().squeeze(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def evaluate_with_metrics(model, loader, criterion, device, num_classes: int) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    total = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            labels_float = labels.float().unsqueeze(1)
            loss = criterion(outputs, labels_float)
            running_loss += loss.item() * images.size(0)
            total += labels.size(0)

            preds = (torch.sigmoid(outputs) >= 0.5).long().squeeze(1)
            for true_label, pred_label in zip(labels.view(-1), preds.view(-1)):
                confusion[true_label.long(), pred_label.long()] += 1

    correct = int(confusion.diag().sum().item())
    accuracy = correct / max(1, total)

    precision_sum = 0.0
    recall_sum = 0.0
    f1_sum = 0.0
    for class_idx in range(num_classes):
        tp = confusion[class_idx, class_idx].item()
        fp = confusion[:, class_idx].sum().item() - tp
        fn = confusion[class_idx, :].sum().item() - tp

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

        precision_sum += precision
        recall_sum += recall
        f1_sum += f1

    avg_loss = running_loss / max(1, total)
    macro_precision = precision_sum / max(1, num_classes)
    macro_recall = recall_sum / max(1, num_classes)
    macro_f1 = f1_sum / max(1, num_classes)

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": macro_precision,
        "recall": macro_recall,
        "f1": macro_f1,
        "confusion": confusion.tolist(),
    }


def save_artifacts(model, class_to_idx, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "deepfake_efficientnet_b0_adv.pth")
    mapping_path = os.path.join(output_dir, "class_mapping_adv.json")

    torch.save(model.state_dict(), model_path)
    with open(mapping_path, "w", encoding="utf-8") as mapping_file:
        json.dump(class_to_idx, mapping_file, indent=2)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a deepfake image classifier.")
    parser.add_argument("--train-dir", default="dataset/train", help="Path to training data")
    parser.add_argument("--val-dir", default="dataset/val", help="Path to validation data")
    parser.add_argument("--test-dir", default="dataset/test", help="Path to test data")
    parser.add_argument("--output-dir", default="models", help="Where to save model artifacts")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="Device to train on: cpu or cuda")
    parser.add_argument(
        "--resume-from",
        default="",
        help="Path to checkpoint to resume from (defaults to best checkpoint if empty)",
    )
    parser.add_argument(
        "--additional-epochs",
        type=int,
        default=0,
        help="If set, run this many extra epochs when resuming",
    )
    args = parser.parse_args()

    return TrainConfig(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        image_size=args.image_size,
        seed=args.seed,
        device=args.device,
        resume_from=args.resume_from,
        additional_epochs=args.additional_epochs,
    )


def main() -> None:
    config = parse_args()
    set_seed(config.seed)

    if not os.path.exists(config.val_dir):
        fallback_val_dir = os.path.join(os.path.dirname(config.val_dir), "valid")
        if os.path.exists(fallback_val_dir):
            config.val_dir = fallback_val_dir
        else:
            fallback_val_dir = os.path.join(os.path.dirname(config.val_dir), "validate")
            if os.path.exists(fallback_val_dir):
                config.val_dir = fallback_val_dir

    train_ds, val_ds, test_ds, train_loader, val_loader, test_loader = build_dataloaders(config)
    if config.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available. Falling back to CPU.")
        config.device = "cpu"
    device = torch.device(config.device)

    model = build_model(num_classes=len(train_ds.classes)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=config.learning_rate)
    best_val_acc = 0.0

    resume_path = config.resume_from
    if not resume_path:
        resume_path = os.path.join(config.output_dir, "deepfake_efficientnet_b0_best_adv.pth")
    if resume_path and os.path.exists(resume_path):
        state_dict = torch.load(resume_path, map_location=device)
        state_dict.pop("features.0.0.weight", None)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Resumed from checkpoint: {resume_path}")
        if missing or unexpected:
            print(f"Checkpoint load: missing={missing} unexpected={unexpected}")

    total_epochs = config.epochs
    if resume_path and os.path.exists(resume_path) and config.additional_epochs > 0:
        total_epochs = config.additional_epochs

    print("Starting training...")

    for epoch in range(total_epochs):
        print(f"Epoch {epoch + 1} started")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch + 1}/{total_epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(config.output_dir, exist_ok=True)
            checkpoint_path = os.path.join(config.output_dir, "deepfake_efficientnet_b0_best_adv.pth")
            torch.save(model.state_dict(), checkpoint_path)

    checkpoint_path = os.path.join(config.output_dir, "deepfake_efficientnet_b0_best_adv.pth")
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded best checkpoint from {checkpoint_path}")

    test_metrics = evaluate_with_metrics(
        model,
        test_loader,
        criterion,
        device,
        num_classes=len(test_ds.classes),
    )
    print(
        "Test metrics "
        f"loss={test_metrics['loss']:.4f} "
        f"acc={test_metrics['accuracy']:.3f} "
        f"precision={test_metrics['precision']:.3f} "
        f"recall={test_metrics['recall']:.3f} "
        f"f1={test_metrics['f1']:.3f}"
    )
    print(f"Confusion matrix: {test_metrics['confusion']}")

    metrics_path = os.path.join(config.output_dir, "test_metrics_adv.json")
    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(test_metrics, metrics_file, indent=2)

    save_artifacts(model, train_ds.class_to_idx, config.output_dir)
    print(f"Saved model to {config.output_dir}")


if __name__ == "__main__":
    main()
