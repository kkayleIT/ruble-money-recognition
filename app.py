"""Локальный сайт для распознавания номинала по фотографии."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser
from io import BytesIO

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
CHECKPOINT = ROOT / "models" / "resnet18_best.pth"
HOST = "127.0.0.1"
PORT = 8765
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MIN_CONFIDENCE = 0.70
LABELS = {
    "coin_1": "Монета 1 ₽", "coin_2": "Монета 2 ₽", "coin_5": "Монета 5 ₽", "coin_10": "Монета 10 ₽",
    "note_50": "Банкнота 50 ₽", "note_100": "Банкнота 100 ₽", "note_200": "Банкнота 200 ₽", "note_5000": "Банкнота 5000 ₽",
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Не найдены веса модели: {CHECKPOINT}")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    image_size = int(checkpoint.get("image_size", 160))
    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return model, classes, preprocess


MODEL, CLASSES, PREPROCESS = load_model()


def classify(data: bytes) -> dict:
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                raise ValueError("Загрузите фотографию в формате JPG, PNG или WebP.")
            if opened.width * opened.height > 30_000_000:
                raise ValueError("Изображение слишком большое. Уменьшите его и попробуйте снова.")
            image = ImageOps.exif_transpose(opened).convert("RGB")
            if min(image.size) < 32:
                raise ValueError("Слишком маленькое изображение. Нужна сторона не менее 32 пикселей.")
            tensor = PREPROCESS(image).unsqueeze(0)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Не получилось открыть файл как фотографию. Попробуйте JPG, PNG или WebP.") from error

    with torch.inference_mode():
        values = torch.softmax(MODEL(tensor), dim=1)[0].tolist()
    ranked = sorted(
        ({"class": name, "label": LABELS.get(name, name), "score": float(score)} for name, score in zip(CLASSES, values)),
        key=lambda item: item["score"], reverse=True,
    )
    return {
        "label": ranked[0]["label"],
        "score": ranked[0]["score"],
        "uncertain": ranked[0]["score"] < MIN_CONFIDENCE,
        "scores": ranked,
    }


class SiteHandler(BaseHTTPRequestHandler):
    def send_bytes(self, status: int, data: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        files = {
            "/": (SITE / "index.html", "text/html; charset=utf-8"),
            "/style.css": (SITE / "style.css", "text/css; charset=utf-8"),
            "/app.js": (SITE / "app.js", "text/javascript; charset=utf-8"),
        }
        item = files.get(self.path)
        if item is None:
            self.send_error(404)
            return
        path, content_type = item
        try:
            self.send_bytes(200, path.read_bytes(), content_type)
        except OSError:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/classify":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("Сначала выберите фотографию.")
            if length > MAX_UPLOAD_BYTES:
                raise ValueError("Файл больше 16 МБ. Уменьшите изображение и загрузите снова.")
            result = classify(self.rfile.read(length))
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_bytes(200, body, "application/json; charset=utf-8")
        except ValueError as error:
            body = json.dumps({"error": str(error)}, ensure_ascii=False).encode("utf-8")
            self.send_bytes(422, body, "application/json; charset=utf-8")

    def log_message(self, format, *args):
        print(f"[{self.log_date_time_string()}] {format % args}")


def main():
    server = ThreadingHTTPServer((HOST, PORT), SiteHandler)
    address = f"http://{HOST}:{PORT}"
    print(f"Сайт запущен: {address}")
    print("Оставьте это окно открытым. Для остановки нажмите Ctrl+C.")
    webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСайт остановлен.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
