"""Сравнение трёх методов на снимках с проверенной разметкой (reference.json)."""
import json
from pathlib import Path

import numpy as np

from detector import detect, load_image

ROOT = Path(__file__).parent


def evaluate(dice, truth):
    """Считает найденные кубики и кубики с верным значением."""
    free = list(dice)
    found = correct = 0
    for x, y, value in truth:
        if not free:
            break
        gaps = [np.hypot(d["center"][0] - x, d["center"][1] - y) for d in free]
        best = int(np.argmin(gaps))
        if gaps[best] < 40:                     # это тот же самый кубик
            die = free.pop(best)
            found += 1
            correct += die["value"] == value
    return found, correct, len(free)            # остаток - лишние рамки


def main():
    reference = json.loads((ROOT / "reference.json").read_text(encoding="utf-8"))
    total = sum(len(v) for v in reference.values())
    print(f"Кубиков в разметке: {total}")
    for method in ("geometry", "split", "template"):
        sums = np.zeros(3, int)
        for name, truth in reference.items():
            dice, _ = detect(load_image(ROOT / "photos" / name), method)
            sums += evaluate(dice, truth)
        found, correct, extra = sums
        print(f"{method:9s} найдено {found}, верно {correct} "
              f"({correct / total:.0%}), лишних {extra}")


if __name__ == "__main__":
    main()
