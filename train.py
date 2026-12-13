"""Обучение простой CNN и ResNet-18, выбор лучшей эпохи по val и оценка на test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights


ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / "data" / "split"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
IMAGE_SIZE = 224
SEED = 42
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class SmallCNN(nn.Module):
    """Три понятных свёрточных блока: признаки, уменьшение размера, классификация."""

    def __init__(self, number_of_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.30), nn.Linear(128, number_of_classes))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(image))


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(8, __import__("os").cpu_count() or 1))


def make_loaders(batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.08),
            interpolation=transforms.InterpolationMode.BILINEAR, fill=(124, 116, 104),
        ),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_data = datasets.ImageFolder(SPLIT / "train", transform=train_transform)
    val_data = datasets.ImageFolder(SPLIT / "val", transform=evaluation_transform)
    test_data = datasets.ImageFolder(SPLIT / "test", transform=evaluation_transform)
    if train_data.classes != val_data.classes or train_data.classes != test_data.classes:
        raise ValueError("Папки классов в train, val и test не совпадают. Запустите prepare_data.py --split заново.")
    kwargs = {"batch_size": batch_size, "num_workers": 0, "pin_memory": torch.cuda.is_available()}
    return (
        DataLoader(train_data, shuffle=True, **kwargs),
        DataLoader(val_data, shuffle=False, **kwargs),
        DataLoader(test_data, shuffle=False, **kwargs),
        train_data.classes,
    )


def create_model(name: str, classes: int, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return SmallCNN(classes)
    if name == "resnet18":
        local_weights = MODELS / "resnet18-f37072fd.pth"
        if pretrained and local_weights.exists():
            model = models.resnet18(weights=None)
            model.load_state_dict(torch.load(local_weights, map_location="cpu", weights_only=True))
        elif pretrained:
            try:
                model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
            except Exception as exc:
                raise RuntimeError(
                    "Не удалось получить предобученные веса ResNet-18. Для первого запуска нужен интернет. "
                    "Сохраните официальный файл resnet18-f37072fd.pth в папку models/ и повторите команду."
                ) from exc
        else:
            model = models.resnet18(weights=None)
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.layer3.parameters():
            parameter.requires_grad = True
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model
    raise ValueError(f"Неизвестная модель: {name}")


def train_one(name: str, train_loader: DataLoader, val_loader: DataLoader, classes: list[str], device: torch.device, epochs: int, patience: int) -> dict:
    model = create_model(name, len(classes), pretrained=(name == "resnet18")).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.001 if name == "cnn" else 0.00015, weight_decay=0.0005)
    loss_function = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": [], "val_macro_f1": []}
    best_f1 = -1.0
    best_epoch = 0
    wait = 0
    checkpoint_path = MODELS / f"{name}_best.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        train_loss, train_accuracy = loss_sum / max(total, 1), correct / max(total, 1)

        model.eval()
        val_loss_sum, val_total = 0.0, 0
        val_actual, val_predicted = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss_sum += loss_function(logits, labels).item() * labels.size(0)
                val_total += labels.size(0)
                val_actual.extend(labels.cpu().tolist())
                val_predicted.extend(logits.argmax(dim=1).cpu().tolist())
        val_loss = val_loss_sum / max(val_total, 1)
        val_accuracy = accuracy_score(val_actual, val_predicted) if val_actual else 0.0
        val_f1 = f1_score(val_actual, val_predicted, average="macro", zero_division=0) if val_actual else 0.0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(float(val_accuracy))
        history["val_macro_f1"].append(float(val_f1))
        print(f"{name} | эпоха {epoch:02d}/{epochs} | train loss={train_loss:.4f}, acc={train_accuracy:.3f} | val loss={val_loss:.4f}, acc={val_accuracy:.3f}, macro-F1={val_f1:.3f}", flush=True)

        if val_f1 > best_f1:
            best_f1, best_epoch, wait = float(val_f1), epoch, 0
            torch.save({"model": name, "state_dict": model.state_dict(), "classes": classes, "image_size": IMAGE_SIZE}, checkpoint_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"Остановка: {patience} эпоха(и) без улучшения val macro-F1.", flush=True)
                break

    curve_path = REPORTS / f"learning_curve_{name}.png"
    plot_learning_curve(history, curve_path, name)
    return {"history": history, "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "checkpoint": str(checkpoint_path.relative_to(ROOT)), "curve": str(curve_path.relative_to(ROOT))}


def plot_learning_curve(history: dict, path: Path, name: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="Обучение")
    axes[0].plot(epochs, history["val_loss"], label="Валидация")
    axes[0].set(title="Функция потерь", xlabel="Эпоха", ylabel="Cross-entropy")
    axes[0].legend()
    axes[1].plot(epochs, history["train_accuracy"], label="Обучение")
    axes[1].plot(epochs, history["val_accuracy"], label="Валидация")
    axes[1].set(title="Доля верных ответов", xlabel="Эпоха", ylabel="Accuracy", ylim=(0, 1))
    axes[1].legend()
    fig.suptitle(f"Кривые обучения: {name}")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_once(name: str, checkpoint_path: Path, test_loader: DataLoader, classes: list[str], device: torch.device) -> dict:
    """Test вызывается только по окончании обучения и нигде не участвует в выборе эпохи."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = create_model(name, len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    actual, predicted, probabilities, paths = [], [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            probability = torch.softmax(logits, dim=1).cpu()
            actual.extend(labels.tolist())
            predicted.extend(probability.argmax(dim=1).tolist())
            probabilities.extend(probability.tolist())
    # ImageFolder сохраняет пути в том же порядке, что и DataLoader без перемешивания.
    paths = [path for path, _ in test_loader.dataset.samples]
    matrix = confusion_matrix(actual, predicted, labels=list(range(len(classes))))
    report = classification_report(actual, predicted, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    result = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "per_class": {name: {"precision": float(report[name]["precision"]), "recall": float(report[name]["recall"]), "f1": float(report[name]["f1-score"]), "support": int(report[name]["support"])} for name in classes},
        "confusion_matrix": matrix.tolist(),
        "classes": classes,
        "test_count": len(actual),
    }
    (REPORTS / f"metrics_{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_confusion(matrix, classes, REPORTS / f"confusion_{name}.png", name)
    save_errors(actual, predicted, probabilities, paths, classes, REPORTS / f"errors_{name}.jpg")
    return result


def refresh_error_gallery(name: str, test_loader: DataLoader, classes: list[str], device: torch.device) -> None:
    """Повторно формирует только иллюстрацию ошибок; метрики и веса не меняются."""
    checkpoint_path = MODELS / f"{name}_best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = create_model(name, len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    actual, predicted, probabilities = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            probability = torch.softmax(logits, dim=1).cpu()
            actual.extend(labels.tolist())
            predicted.extend(probability.argmax(dim=1).tolist())
            probabilities.extend(probability.tolist())
    paths = [path for path, _ in test_loader.dataset.samples]
    save_errors(actual, predicted, probabilities, paths, classes, REPORTS / f"errors_{name}.jpg")
    print(f"Галерея ошибок обновлена: reports/errors_{name}.jpg")


def plot_confusion(matrix: np.ndarray, classes: list[str], path: Path, name: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Правильный класс")
    ax.set_title(f"Матрица ошибок: {name}")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_errors(actual: list[int], predicted: list[int], probabilities: list[list[float]], paths: list[str], classes: list[str], path: Path, limit: int = 6) -> None:
    from PIL import Image, ImageDraw, ImageFont

    wrong = [i for i, (truth, guess) in enumerate(zip(actual, predicted)) if truth != guess][:limit]
    if not wrong:
        return
    width, height = 280, 245
    columns = 3
    rows = (len(wrong) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for pos, index in enumerate(wrong):
        image = Image.open(paths[index]).convert("RGB")
        image.thumbnail((width - 16, 185))
        x, y = (pos % columns) * width + 8, (pos // columns) * height + 5
        sheet.paste(image, (x, y))
        conf = probabilities[index][predicted[index]]
        draw.text((x, y + 190), f"True: {classes[actual[index]]}", fill="black", font=font)
        draw.text((x, y + 208), f"Predicted: {classes[predicted[index]]} ({conf:.1%})", fill="black", font=font)
    sheet.save(path, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "resnet18", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--refresh-errors", choices=["cnn", "resnet18"], help="перестроить галерею примеров ошибок без изменения модели и метрик")
    args = parser.parse_args()
    if not (SPLIT / "train").exists():
        raise SystemExit("Сначала выполните: python prepare_data.py --split")
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(MODELS / ".torch_cache"))
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}. Изображение: {IMAGE_SIZE} x {IMAGE_SIZE}.", flush=True)
    train_loader, val_loader, test_loader, classes = make_loaders(args.batch_size)
    if args.refresh_errors:
        refresh_error_gallery(args.refresh_errors, test_loader, classes, device)
        return
    choices = ["cnn", "resnet18"] if args.model == "all" else [args.model]
    split_counts = {}
    for split_name in ("train", "val", "test"):
        folder = SPLIT / split_name
        split_counts[split_name] = {class_name: len(list((folder / class_name).glob("*.jpg"))) for class_name in classes}
    manifest_path = REPORTS / "split_manifest.csv"
    manifest_bytes = manifest_path.read_bytes() if manifest_path.exists() else b""
    split_signature = hashlib.sha256(manifest_bytes).hexdigest()
    results_path = REPORTS / "results.json"
    if results_path.exists():
        try:
            previous = json.loads(results_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            previous = {}
    else:
        previous = {}
    same_split = previous.get("split_signature") == split_signature and previous.get("classes") == classes
    results = {
        "device": str(device), "classes": classes, "split_counts": split_counts,
        "split_signature": split_signature,
        "models": previous.get("models", {}) if same_split else {},
    }

    for name in choices:
        training = train_one(name, train_loader, val_loader, classes, device, args.epochs, args.patience)
        metrics = evaluate_once(name, ROOT / training["checkpoint"], test_loader, classes, device)
        results["models"][name] = {**training, "test": metrics}
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Итог {name}: test accuracy={metrics['accuracy']:.3f}; macro-F1={metrics['macro_f1']:.3f}.", flush=True)

    print(f"Результаты записаны: {(REPORTS / 'results.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
