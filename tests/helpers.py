#
# генерация синтетических кадров
#

from typing import Tuple
import cv2
import numpy as np


def make_sharp_image() -> np.ndarray:
    """ синтетический четкий кадр (128x128 RGB) с наклонными и округлыми контурами (без пиксельной сетки)."""
    h, w = 128, 128
    # Плавный фоновый градиент с нормальной освещенностью (~135)
    x = np.linspace(110, 160, w, dtype=np.uint8)
    y = np.linspace(110, 160, h, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    img = np.stack([xv, yv, ((xv.astype(np.uint16) + yv.astype(np.uint16)) // 2).astype(np.uint8)], axis=-1)

    # Контрастные округлые и наклонные элементы (дают высокую резкость и низкую ортогональную пикселизацию)
    cv2.circle(img, (44, 44), 26, (30, 30, 30), 3)
    cv2.circle(img, (44, 44), 14, (230, 230, 230), -1)
    cv2.circle(img, (88, 84), 24, (40, 180, 90), -1)
    cv2.ellipse(img, (86, 38), (22, 12), 35, 0, 360, (220, 60, 60), 2)
    cv2.line(img, (16, 110), (112, 20), (25, 25, 25), 2)
    cv2.line(img, (20, 75), (95, 115), (240, 240, 240), 2)
    return img

def make_sharp_chessboard_image() -> np.ndarray:
    """ синтетический четкий кадр (128x128 RGB) с шахматным узором и контрастными фигурами 
        может вызывать ложное срабатывание детектора пикселизации
    """
    h, w = 128, 128
    img = np.full((h, w, 3), 140, dtype=np.uint8)

    for y in range(16, 112, 8):
        for x in range(16, 64, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                img[y : y + 8, x : x + 8] = [30, 30, 30]
            else:
                img[y : y + 8, x : x + 8] = [220, 220, 220]

    cv2.circle(img, (96, 64), 24, (40, 180, 90), -1)
    cv2.line(img, (72, 20), (120, 108), (230, 60, 60), 2)
    return img



def make_blurred_image(sharp_img: np.ndarray) -> np.ndarray:
    """ Сильно размытая копия четкого кадра """
    return cv2.GaussianBlur(sharp_img, (45, 45), sigmaX=18.0)


def make_gradient_and_pixelated() -> Tuple[np.ndarray, np.ndarray]:
    """ Возвращает пару: (плавный градиент, его пикселизированная версия 8x) """
    x = np.linspace(50, 200, 128, dtype=np.uint8)
    y = np.linspace(60, 180, 128, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    b = ((xv.astype(np.uint16) + yv.astype(np.uint16)) // 2).astype(np.uint8)
    gradient = np.stack([xv, yv, b], axis=-1)

    h, w = gradient.shape[:2]
    small = cv2.resize(gradient, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return gradient, pixelated
