"""Проверка фото, создание RGB-копий, отчёта об очистке и train/val/test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
SPLIT = ROOT / "data" / "split"
REPORTS = ROOT / "reports"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
IMAGE_SIZE = 224
MIN_SIDE = 64
NEAR_DUPLICATE_DISTANCE = 4
SEED = 42


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def open_rgb(path: Path) -> Image.Image:
    """Pillow не читает HEIC из коробки; FFmpeg передаёт такой кадр как PNG."""
    if path.suffix.lower() in {".heic", ".heif"}:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("не найден ffmpeg (нужен для фотографий HEIC)")
        result = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
            capture_output=True,
            check=False,
        )
        if result.returncode or not result.stdout:
            raise ValueError("FFmpeg не смог прочитать HEIC")
        image = Image.open(io.BytesIO(result.stdout))
    else:
        image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    image.load()
    return image.convert("RGB")


def square_rgb(image: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def dhash(image: Image.Image) -> int:
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(small.get_flattened_data())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


def hamming(first: int, second: int) -> int:
    return (first ^ second).bit_count()


def prepare_one(source: Path, class_name: str) -> tuple[dict[str, str], Image.Image | None]:
    row = {"class": class_name, "source": str(source.relative_to(ROOT)), "status": "ok", "reason": "", "md5": "", "dhash": "", "width": "", "height": "", "clean_file": ""}
    try:
        row["md5"] = md5_file(source)
        image = open_rgb(source)
        width, height = image.size
        row["width"], row["height"] = str(width), str(height)
        if min(width, height) < MIN_SIDE:
            row["status"], row["reason"] = "removed", f"сторона меньше {MIN_SIDE} пикселей"
            return row, None
        normalized = square_rgb(image)
        perceptual = dhash(normalized)
        row["dhash"] = f"{perceptual:016x}"
        return row, normalized
    except Exception as exc:
        row["status"], row["reason"] = "removed", f"не читается: {type(exc).__name__}: {exc}"
        return row, None


def discover_classes() -> list[Path]:
    folders = sorted(path for path in RAW.iterdir() if path.is_dir()) if RAW.exists() else []
    if len(folders) < 3:
        raise SystemExit(f"Ожидались папки классов в {RAW}; найдено: {len(folders)}")
    return folders


def clean_dataset() -> list[dict[str, str]]:
    REPORTS.mkdir(parents=True, exist_ok=True)
    marker = CLEAN / ".generated_by_prepare_data"
    if CLEAN.exists() and not marker.exists() and any(CLEAN.iterdir()):
        raise SystemExit(f"Папка {CLEAN} не помечена как результат скрипта. Перенесите её вручную или проверьте содержимое.")
    if marker.exists():
        shutil.rmtree(CLEAN)
    CLEAN.mkdir(parents=True, exist_ok=True)
    (CLEAN / ".generated_by_prepare_data").write_text("generated; safe to rebuild\n", encoding="utf-8")
    records: list[dict[str, str]] = []
    exact_seen: dict[str, dict[str, str]] = {}
    hashes_by_class: dict[str, list[tuple[int, str]]] = defaultdict(list)
    rows_by_class: dict[str, list[dict[str, str]]] = defaultdict(list)

    jobs = [(source, folder.name) for folder in discover_classes() for source in sorted(folder.rglob("*")) if source.is_file() and source.suffix.lower() in EXTENSIONS]
    print(f"Проверяю {len(jobs)} файлов в 6 параллельных потоках…", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, (row, normalized) in enumerate(pool.map(lambda job: prepare_one(*job), jobs), start=1):
            class_name = row["class"]
            out_dir = CLEAN / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            if row["status"] == "ok" and normalized is not None:
                if row["md5"] in exact_seen:
                    previous = exact_seen[row["md5"]]
                    row["status"], row["reason"] = "removed", "точный дубликат"
                    if previous["class"] != class_name:
                        previous["reason"] = "точный дубликат в другом классе; возможна ошибка разметки"
                        row["reason"] = "точный дубликат в другом классе; возможна ошибка разметки"
                else:
                    perceptual = int(row["dhash"], 16)
                    near = next(((old_hash, old_file) for old_hash, old_file in hashes_by_class[class_name] if hamming(perceptual, old_hash) <= NEAR_DUPLICATE_DISTANCE), None)
                    if near:
                        row["status"], row["reason"] = "removed", f"почти дубликат {near[1]} (dHash ≤ {NEAR_DUPLICATE_DISTANCE})"
                    else:
                        target = out_dir / f"{row['md5'][:16]}.jpg"
                        normalized.save(target, "JPEG", quality=94, optimize=True)
                        row["clean_file"] = str(target.relative_to(ROOT))
                        hashes_by_class[class_name].append((perceptual, row["clean_file"]))
                        rows_by_class[class_name].append(row)
                        exact_seen[row["md5"]] = row
            records.append(row)
            if index % 100 == 0:
                print(f"  обработано {index}/{len(jobs)}", flush=True)

    audit_path = REPORTS / "dataset_audit.csv"
    with audit_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else ["class", "source", "status", "reason", "md5", "dhash", "width", "height", "clean_file"])
        writer.writeheader()
        writer.writerows(records)
    write_summary(records)
    make_contact_sheets(rows_by_class)
    print(f"Проверено: {len(records)}; таблица: {audit_path.relative_to(ROOT)}")
    print_summary(records)
    return records


def counts(records: list[dict[str, str]]) -> dict[str, tuple[int, int]]:
    result: dict[str, tuple[int, int]] = {}
    for folder in discover_classes():
        name = folder.name
        class_rows = [r for r in records if r["class"] == name]
        result[name] = (len(class_rows), sum(r["status"] == "ok" for r in class_rows))
    return result


def write_summary(records: list[dict[str, str]]) -> None:
    lines = ["# Проверка датасета", "", "| Класс | Было файлов | Удалено | Осталось |", "|---|---:|---:|---:|"]
    for name, (before, after) in counts(records).items():
        lines.append(f"| {name} | {before} | {before-after} | {after} |")
    reasons: dict[str, int] = defaultdict(int)
    for row in records:
        if row["status"] != "ok":
            reason = row["reason"]
            if reason.startswith("почти дубликат"):
                reason = f"почти дубликат (dHash ≤ {NEAR_DUPLICATE_DISTANCE})"
            elif reason.startswith("точный дубликат"):
                reason = "точный дубликат"
            elif reason.startswith("не читается"):
                reason = "не читается"
            reasons[reason] += 1
    lines.extend(["", "## Причины исключения", ""])
    if reasons:
        lines.extend(f"- {reason}: {number}" for reason, number in sorted(reasons.items()))
    else:
        lines.append("По автоматическим проверкам файлы не исключены.")
    lines.extend(["", "MD5 проверяет совпадение исходных файлов побайтно. dHash ищет визуально близкие снимки; порог в этой работе равен четырём битам из 64. Перед окончательным выводом нужно просмотреть контактные листы и вручную проверить разметку.", ""])
    (REPORTS / "dataset_audit.md").write_text("\n".join(lines), encoding="utf-8")


def print_summary(records: list[dict[str, str]]) -> None:
    for name, (before, after) in counts(records).items():
        print(f"  {name:12s} было {before:4d}, осталось {after:4d}, исключено {before-after:4d}")


def make_contact_sheets(rows_by_class: dict[str, list[dict[str, str]]]) -> None:
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for class_name, rows in rows_by_class.items():
        paths = [ROOT / row["clean_file"] for row in rows]
        for start in range(0, len(paths), 64):
            batch = paths[start : start + 64]
            sheet = Image.new("RGB", (8 * 150, 8 * 175), "#e9edf2")
            draw = ImageDraw.Draw(sheet)
            for idx, path in enumerate(batch):
                image = Image.open(path).convert("RGB")
                image.thumbnail((138, 138))
                x, y = (idx % 8) * 150 + 6, (idx // 8) * 175 + 4
                sheet.paste(image, (x, y))
                draw.text((x, y + 142), f"{start+idx+1:03d} {path.stem[:9]}", fill="#18212e", font=font)
            title = Image.new("RGB", (sheet.width, 32), "white")
            ImageDraw.Draw(title).text((8, 8), f"{class_name}: images {start+1}-{start+len(batch)}", fill="#18212e", font=font)
            combined = Image.new("RGB", (sheet.width, sheet.height + title.height), "white")
            combined.paste(title, (0, 0))
            combined.paste(sheet, (0, title.height))
            combined.save(REPORTS / f"contact_{class_name}_{start//64+1}.jpg", quality=88)


def group_for_file(path: Path, records: list[dict[str, str]]) -> str:
    """Номера фото, снятые подряд в одной серии, не разносятся между выборками."""
    row = next(r for r in records if r["clean_file"] == str(path.relative_to(ROOT)))
    source_name = Path(row["source"]).stem
    digits = "".join(ch for ch in source_name if ch.isdigit())
    if source_name.lower().startswith("img_") and digits:
        return f"img_series_{int(digits)//8}"
    return f"file_{row['md5']}"


def make_splits(records: list[dict[str, str]]) -> None:
    import random

    rng = random.Random(SEED)
    valid = [r for r in records if r["status"] == "ok" and r["clean_file"]]
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    class_totals: dict[str, int] = defaultdict(int)
    for row in valid:
        group = group_for_file(ROOT / row["clean_file"], records)
        groups[group].append(row)
        class_totals[row["class"]] += 1
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    split_marker = SPLIT / ".generated_by_prepare_data"
    if SPLIT.exists() and not split_marker.exists() and any(SPLIT.iterdir()):
        raise SystemExit(f"Папка {SPLIT} не помечена как результат скрипта. Проверьте содержимое перед пересозданием.")
    if split_marker.exists():
        shutil.rmtree(SPLIT)
    for split in ratios:
        (SPLIT / split).mkdir(parents=True, exist_ok=True)
    split_marker.write_text("generated; safe to rebuild\n", encoding="utf-8")

    manifest = []
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1]), reverse=True)
    targets = {name: {"train": total * 0.70, "val": total * 0.15, "test": total * 0.15} for name, total in class_totals.items()}
    sizes = {name: {split: 0 for split in ratios} for name in class_totals}
    for group, items in group_items:
        per_class: dict[str, int] = defaultdict(int)
        for row in items:
            per_class[row["class"]] += 1
        def score(split: str) -> float:
            # Одну серию нельзя разносить между train, val и test, даже если в ней
            # есть фотографии разных классов.
            return sum(
                max(0.0, targets[name][split] - sizes[name][split]) / max(class_totals[name], 1) * count
                for name, count in per_class.items()
            )
        split = max(ratios, key=score)
        for row in items:
            class_name = row["class"]
            source = ROOT / row["clean_file"]
            destination_dir = SPLIT / split / class_name
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination = destination_dir / source.name
            shutil.copy2(source, destination)
            manifest.append({"class": class_name, "split": split, "group": group, "file": str(destination.relative_to(ROOT))})
            sizes[class_name][split] += 1
    for class_name in sorted(class_totals):
        values = sizes[class_name]
        print(f"  {class_name:12s} train={values['train']:3d} val={values['val']:3d} test={values['test']:3d}")

    with (REPORTS / "split_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["class", "split", "group", "file"])
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Разбиение создано в {SPLIT.relative_to(ROOT)} (seed={SEED}).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="store_true", help="после проверки создать train/val/test")
    parser.add_argument("--split-only", action="store_true", help="повторно создать разбиение по готовой таблице аудита")
    parser.add_argument("--contacts-only", action="store_true", help="перестроить контактные листы по существующей таблице аудита")
    args = parser.parse_args()
    if args.contacts_only:
        audit_path = REPORTS / "dataset_audit.csv"
        if not audit_path.exists():
            raise SystemExit("Сначала запустите проверку: python prepare_data.py")
        with audit_path.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        rows_by_class = defaultdict(list)
        for row in records:
            if row["status"] == "ok" and row["clean_file"]:
                rows_by_class[row["class"]].append(row)
        make_contact_sheets(rows_by_class)
        print("Контактные листы обновлены.")
        return
    if args.split_only:
        audit_path = REPORTS / "dataset_audit.csv"
        if not audit_path.exists():
            raise SystemExit("Сначала запустите проверку: python prepare_data.py")
        with audit_path.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        make_splits(records)
        return
    records = clean_dataset()
    if args.split:
        make_splits(records)


if __name__ == "__main__":
    main()
