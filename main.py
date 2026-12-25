"""Запуск распознавания: python main.py  (или python main.py путь_к_фото)."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import matplotlib
matplotlib.use("Agg")            # графики сохраняются в файл, окно не нужно
import matplotlib.pyplot as plt
import numpy as np

from detector import detect, load_image

ROOT = Path(__file__).parent


def save_image(path, image):
    """Сохраняет картинку (работает и с русскими буквами в пути)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(path))


def draw(image, dice):
    """Рисует рамки и значения, а сверху - итог по снимку."""
    out = image.copy()
    for die in dice:
        x, y = (int(v) for v in die["center"])
        cv.rectangle(out, (x - 38, y - 38), (x + 38, y + 38), (0, 255, 255), 3)
        cv.putText(out, str(die["value"]), (x - 38, y - 44),
                   cv.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 4)
    total = sum(die["value"] for die in dice)
    cv.putText(out, f"Dice: {len(dice)}  Sum: {total}", (40, 70),
               cv.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
    return out


def make_stages(image, stages, result):
    """Коллаж: исходное фото, дно коробки, маска кубиков, точки, результат."""
    floor = cv.bitwise_and(image, image, mask=stages["floor"])
    masks = cv.cvtColor(stages["masks"], cv.COLOR_GRAY2BGR)
    pips = image.copy()
    for x, y in stages["pips"]:
        cv.circle(pips, (int(x), int(y)), 10, (255, 0, 255), 3)
    tiles = []
    titles = ["1. Photo", "2. Box floor", "3. Dice mask", "4. Pips", "5. Result"]
    for title, tile in zip(titles, [image, floor, masks, pips, result]):
        tile = cv.resize(tile, (700, 525))
        cv.putText(tile, title, (15, 510), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        tiles.append(tile)
    tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])


def save_chart(counts, path):
    """Столбчатая диаграмма: сколько раз выпало каждое значение."""
    total = max(sum(counts), 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(range(1, 7), counts, color="#4a78b5")
    ax.bar_label(bars, [f"{c} ({c / total:.0%})" for c in counts])
    ax.set_xlabel("Значение верхней грани")
    ax.set_ylabel("Количество кубиков")
    ax.set_title(f"Распределение значений, всего кубиков: {sum(counts)}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Распознавание граней кубиков")
    parser.add_argument("input", nargs="?", default=ROOT / "photos", type=Path,
                        help="фото или папка с фото (по умолчанию photos)")
    parser.add_argument("-o", "--output", default=ROOT / "results", type=Path)
    args = parser.parse_args()

    files = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        parser.error(f"Фотографии не найдены: {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)

    counts, rows = [0] * 6, []
    for path in files:
        image = load_image(path)
        dice, stages = detect(image)
        for die in dice:
            counts[die["value"] - 1] += 1
        total = sum(die["value"] for die in dice)
        rows.append([path.name, len(dice), total])
        print(f"{path.name}: кубиков - {len(dice)}, сумма очков - {total}")

        result = draw(image, dice)
        save_image(args.output / "marked" / path.name, cv.resize(result, (1200, 900))
                   if result.shape[:2] == (1500, 2000) else result)
        save_image(args.output / "stages" / path.name, make_stages(image, stages, result))

    with open(args.output / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["photo", "dice", "sum"])
        writer.writerows(rows)
    save_chart(counts, args.output / "distribution.png")
    print(f"Всего кубиков: {sum(counts)}. Результаты в папке {args.output}")


if __name__ == "__main__":
    main()
