"""Распознавание верхних граней игральных кубиков на фотографии (только OpenCV).

Этапы: дно коробки -> маска кубиков -> разделение соприкасающихся кубиков
-> поиск точек -> определение значения грани.
Все размеры в пикселях заданы для снимка шириной WIDTH.
"""
from itertools import combinations

import cv2 as cv
import numpy as np

WIDTH = 2000                     # к этой ширине приводится каждый снимок
MIN_DIE_AREA = 2000              # пятна меньше этой площади - не кубики
PEAK_WINDOW = 45                 # минимальное расстояние между центрами кубиков
PIP_AREA = (110, 480)            # допустимая площадь точки на верхней грани
MAX_ELONGATION = 1.65            # точки на боковых гранях вытянуты, отсекаем их
MAX_ERROR = 4.5                  # допустимое отклонение точек от шаблона, пиксели

# Идеальное расположение точек относительно центра грани (в пикселях).
C = 16
PATTERNS = {
    1: [(0, 0)],
    2: [(-C, -C), (C, C)],
    3: [(-C, -C), (0, 0), (C, C)],
    4: [(-C, -C), (C, -C), (-C, C), (C, C)],
    5: [(-C, -C), (C, -C), (0, 0), (-C, C), (C, C)],
    6: [(-14, -19), (-14, 0), (-14, 19), (14, -19), (14, 0), (14, 19)],
}


def load_image(path):
    """Читает снимок и масштабирует его до ширины WIDTH."""
    # imdecode вместо imread: так работают и пути с русскими буквами в Windows.
    image = cv.imdecode(np.fromfile(str(path), np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    scale = WIDTH / image.shape[1]
    return cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)


def fill_holes(mask):
    """Заливает небольшие дыры в пятнах и убирает пятна меньше кубика.

    Большие просветы между соседними кубиками остаются пустыми.
    """
    contours, tree = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    result = mask.copy()
    if tree is None:
        return result
    for contour, info in zip(contours, tree[0]):
        is_hole = info[3] >= 0
        area = cv.contourArea(contour)
        if is_hole and area < 1500:
            cv.drawContours(result, [contour], -1, 255, cv.FILLED)
        elif not is_hole and area < MIN_DIE_AREA:
            cv.drawContours(result, [contour], -1, 0, cv.FILLED)
    return result


def find_floor(hsv):
    """Находит дно коробки: самую большую область цвета картона."""
    cardboard = cv.inRange(hsv, (8, 30, 55), (35, 170, 245))
    cardboard = cv.morphologyEx(cardboard, cv.MORPH_OPEN, np.ones((9, 9), np.uint8))
    contours, _ = cv.findContours(cardboard, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    floor = np.zeros(cardboard.shape, np.uint8)
    # Выпуклая оболочка возвращает внутрь дна кубики, лежащие у стенки.
    hull = cv.convexHull(max(contours, key=cv.contourArea))
    cv.drawContours(floor, [hull], -1, 255, cv.FILLED)
    return cv.dilate(floor, np.ones((15, 15), np.uint8))


def round_blobs(binary):
    """Возвращает центры пятен, похожих на точку кубика: нужный размер и форма."""
    centers = []
    contours, _ = cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    for contour in contours:
        area = cv.contourArea(contour)
        if not PIP_AREA[0] <= area <= PIP_AREA[1]:
            continue
        _, (w, h), _ = cv.minAreaRect(contour)
        if max(w, h) / max(min(w, h), 1) > MAX_ELONGATION:
            continue
        if area / cv.contourArea(cv.convexHull(contour)) < 0.8:   # не круг
            continue
        m = cv.moments(contour)
        centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return centers


def surrounded_by(mask, point, radius=13):
    """Доля пикселей маски на окружности вокруг точки."""
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    xs = np.clip((point[0] + radius * np.cos(angles)).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip((point[1] + radius * np.sin(angles)).astype(int), 0, mask.shape[0] - 1)
    return np.count_nonzero(mask[ys, xs]) / len(angles)


def find_dice(hsv, gray, floor):
    """Для каждого цвета кубиков строит маску и находит точки на них.

    Точка - это круглое пятно, вокруг которого в основном цвет кубика.
    """
    ranges = {
        "black": [((0, 0, 0), (180, 255, 68))],
        "red": [((0, 120, 80), (7, 255, 255)), ((170, 120, 80), (180, 255, 255))],
        "green": [((45, 80, 50), (95, 255, 255))],
        "white": [((0, 0, 165), (180, 40, 255))],
    }
    # Тёмные точки ищем на белых кубиках, светлые - на всех остальных.
    light = {"black": 125, "red": 155, "green": 155}
    result = {}
    for color, parts in ranges.items():
        mask = np.zeros(floor.shape, np.uint8)
        for low, high in parts:
            mask |= cv.inRange(hsv, low, high)
        mask &= floor
        # Открытие убирает мелкий шум на картоне.
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))

        if color == "white":
            binary = cv.inRange(gray, 0, 95)
        else:
            binary = cv.inRange(gray, light[color], 255)
        binary = cv.morphologyEx(binary & floor, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        pips = [p for p in round_blobs(binary) if surrounded_by(mask, p) > 0.4]

        # Добавляем точки в маску: у края грани они образуют "выемки".
        for x, y in pips:
            cv.circle(mask, (int(x), int(y)), 13, 255, cv.FILLED)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        result[color] = (fill_holes(mask), pips)
    return result


def split_dice(mask):
    """Разделяет соприкасающиеся кубики.

    Центр кубика - точка, максимально удалённая от фона (локальный максимум
    distance transform). Все кубики одного размера, поэтому каждый пиксель
    маски можно отнести к ближайшему центру.
    Возвращает карту меток: 0 - не кубик, 1 и выше - номера кубиков.
    """
    distance = cv.distanceTransform(mask, cv.DIST_L2, 5)
    window = np.ones((PEAK_WINDOW, PEAK_WINDOW), np.uint8)
    peaks = (distance == cv.dilate(distance, window)) & (distance > 20)
    # Соседние пиксели одного максимума объединяются в один центр.
    peaks = cv.dilate(peaks.astype(np.uint8), np.ones((9, 9), np.uint8))
    count, _, _, centers = cv.connectedComponentsWithStats(peaks)
    labels = np.zeros(mask.shape, np.int32)
    if count < 2:
        return labels
    ys, xs = np.nonzero(mask)
    pixels = np.stack([xs, ys], axis=1)
    # centers[0] - это фон, поэтому берём центры начиная с первого.
    gaps = np.linalg.norm(pixels[:, None] - centers[None, 1:], axis=2)
    labels[ys, xs] = gaps.argmin(axis=1) + 1
    return labels


def build_variants(value):
    """Все повороты (шаг 3 градуса) и масштабы шаблона одной грани."""
    ideal = np.array(PATTERNS[value], float)
    variants = []
    for angle in np.radians(np.arange(0, 180, 3)):
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        for scale in (0.9, 1.0, 1.1):
            variants.append(ideal @ rotation.T * scale)
    return np.array(variants)


# Считаются один раз при запуске, чтобы не строить шаблоны заново.
VARIANTS = {value: build_variants(value) for value in PATTERNS}


# Шестёрка, у которой одна точка пропала из-за блика: 6 вариантов по 5 точек.
for missing in range(6):
    partial = np.delete(VARIANTS[6], missing, axis=1)
    partial = partial - partial.mean(axis=1, keepdims=True)
    VARIANTS.setdefault("6-", []).extend(partial)
VARIANTS["6-"] = np.array(VARIANTS["6-"])


def pattern_error(points, value):
    """Насколько точки отличаются от шаблона грани при лучшем повороте и масштабе."""
    points = points - points.mean(axis=0)
    # gaps[v, i, j] - расстояние от точки i до позиции j в варианте шаблона v.
    gaps = np.linalg.norm(points[None, :, None] - VARIANTS[value][:, None], axis=3)
    nearest = np.sort(gaps.argmin(axis=2), axis=1)
    valid = (nearest == np.arange(len(points))).all(axis=1)   # позиции не повторяются
    if not valid.any():
        return np.inf
    return np.sqrt((gaps[valid].min(axis=2) ** 2).mean(axis=1)).min()


def group_pips(pips):
    """Основной метод: собирает грани прямо из точек, без разделения кубиков.

    Сначала ищутся шестёрки, затем пятёрки и так далее - иначе часть
    шестёрки могла бы сойти за четвёрку. Одна точка входит только в одну грань.
    Возвращает список (значение, использованные точки).
    """
    points = np.array(pips, float).reshape(-1, 2)
    if not len(points):
        return []
    distances = np.linalg.norm(points[:, None] - points[None], axis=2)
    used, faces, centers = set(), [], []

    # "6-" - неполная шестёрка: все 6 точек найти удалось не всегда.
    for key in (6, "6-", 5, 4, 3, 2):
        value = 6 if key == "6-" else key
        size = 5 if key == "6-" else key
        candidates = {}
        for first in range(len(points)):
            near = [j for j in range(first + 1, len(points))
                    if distances[first, j] < 56 and j not in used]
            if first in used:
                continue
            for rest in combinations(near, size - 1):
                subset = (first, *rest)
                if distances[np.ix_(subset, subset)].max() > 54:
                    continue
                error = pattern_error(points[list(subset)], key)
                if error <= MAX_ERROR:
                    candidates[subset] = error
        # Самые точные совпадения принимаются первыми.
        for subset in sorted(candidates, key=candidates.get):
            center = points[list(subset)].mean(axis=0)
            if used.intersection(subset):
                continue
            if any(np.linalg.norm(center - c) < 55 for c in centers):
                continue
            used.update(subset)
            centers.append(center)
            faces.append((value, points[list(subset)]))

    # Оставшиеся одиночные точки - единицы. Точки рядом с уже найденной
    # гранью относятся к боковым сторонам того же кубика.
    for i, point in enumerate(points):
        if i not in used and all(np.linalg.norm(point - c) >= 48 for c in centers):
            centers.append(point)
            faces.append((1, point[None]))
    return faces


def read_value(pips):
    """Выбирает самый полный шаблон, совпадающий с точками кубика.

    Лишние точки (обычно с боковой грани) при этом отбрасываются.
    Возвращает (значение, использованные точки) или (None, []).
    """
    points = np.array(pips, float)
    for value in range(min(6, len(points)), 1, -1):
        options = [(pattern_error(points[list(s)], value), s)
                   for s in combinations(range(len(points)), value)]
        error, subset = min(options)
        if error <= MAX_ERROR:
            return value, points[list(subset)]
    if len(points):
        return 1, points[:1]
    return None, []


def read_by_template(gray, center, color):
    """Второй способ: сравнение картинки грани с нарисованными шаблонами 1-6."""
    size = 76
    patch = cv.getRectSubPix(gray, (size, size), center).astype(np.float32)
    if color == "white":
        patch = 255 - patch                       # точки всегда делаем светлыми
    best_score, best_value = -1.0, None
    for value, pattern in PATTERNS.items():
        template = np.zeros((64, 64), np.float32)
        for x, y in pattern:
            cv.circle(template, (32 + x, 32 + y), 9, 255, cv.FILLED)
        for angle in range(0, 180, 6):
            matrix = cv.getRotationMatrix2D((32, 32), angle, 1)
            rotated = cv.warpAffine(template, matrix, (64, 64))
            score = cv.matchTemplate(patch, rotated, cv.TM_CCOEFF_NORMED).max()
            if score > best_score:
                best_score, best_value = score, value
    return best_value if best_score >= 0.5 else None


def split_faces(mask, pips):
    """Второй метод: разделить кубики по маске и прочитать каждый отдельно."""
    labels = split_dice(mask)
    faces = []
    for label in range(1, labels.max() + 1):
        inside = [p for p in pips if labels[int(p[1]), int(p[0])] == label]
        value, used = read_value(inside)
        if value is not None:
            faces.append((value, used))
    return faces


def detect(image, method="geometry"):
    """Находит кубики на снимке.

    method: "geometry" (основной), "split" (разделение маски)
    или "template" (сравнение картинки грани с нарисованными шаблонами).
    Возвращает (список кубиков, промежуточные изображения).
    """
    if method not in ("geometry", "split", "template"):
        raise ValueError(f"Неизвестный метод: {method}")
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    floor = find_floor(hsv)

    dice, all_pips = [], []
    all_masks = np.zeros_like(floor)
    for color, (mask, pips) in find_dice(hsv, gray, floor).items():
        all_masks |= mask
        all_pips += pips
        faces = split_faces(mask, pips) if method == "split" else group_pips(pips)
        for value, used in faces:
            center = tuple(float(v) for v in used.mean(axis=0))
            if method == "template":
                value = read_by_template(gray, center, color)
                if value is None:
                    continue
            dice.append({"value": value, "color": color, "center": center})

    stages = {"floor": floor, "masks": all_masks, "pips": all_pips}
    return dice, stages
