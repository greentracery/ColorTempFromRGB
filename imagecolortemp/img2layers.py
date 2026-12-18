##
## ImageColorTemp IMG2Layers module
## - Get RGB (CMYK) matrix & average RGB (CMYK) values for frame/image
##
## https://github.com/greentracery/ImageColorTemp
##

from typing import List, Sequence, Tuple, Union
import numpy as np
from PIL import Image


class IMG2Layers:
    """Get R,G,B (C,M,Y,K) layers from image, convert color spaces, and calculate average color values & brightness.
    Получение слоёв R,G,B (C,M,Y,K) из изображения, конвертация цветовых пространств, расчёт средних значений цвета и яркости.
    
    property: MODES: 'mean' or 'median' (среднее арифметическое или медиана)
    
    method: img_from_array: Return Pillow Image from numpy array / Возвращает объект Pillow Image из массива numpy
    method: img_to_array: Return numpy.array from image file / Возвращает массив numpy из файла изображения
    method: get_rgb_matrix: Return tuple of numpy.arrays for each color layer (R,G,B) / Возвращает кортеж массивов numpy для каждого цветового слоя (R,G,B)
    method: get_cmyk_matrix: Return tuple of numpy.arrays for each color layer (C,M,Y,K) / Возвращает кортеж массивов numpy для каждого цветового слоя (C,M,Y,K)
    method: get_average_colorvalues: Return average (mean or median) value for all pixels for each color layer / Возвращает среднее (mean или median) значение по всем пикселям для каждого слоя
    method: get_mean_colorvalues: Return mean value for all pixels for each color layer / Возвращает среднее арифметическое значение по всем пикселям для каждого слоя
    method: get_median_colorvalues: Return median value for all pixels for each color layer / Возвращает медианное значение по всем пикселям для каждого слоя
    method: get_average_brightness: Return average image brightness in [0..100] range / Возвращает среднюю яркость изображения в диапазоне [0..100]
    method: rgb_to_cmyk: Convert 3-channel RGB/BGR array to 4-channel CMYK array / Конвертирует 3-канальный массив RGB/BGR в 4-канальный массив CMYK
    method: cmyk_to_rgb: Convert 4-channel CMYK array to 3-channel RGB/BGR array / Конвертирует 4-канальный массив CMYK в 3-канальный массив RGB/BGR
    """

    MODES = ('mean', 'median')

    @staticmethod
    def img_from_array(
        img: np.ndarray
    ) -> Image.Image:
        """Return Pillow Image from numpy array.
        Возвращает объект Pillow Image из массива numpy.
        
        :param img: numpy.array / массив numpy
        :return: Pillow Image / объект изображения Pillow
        """
        return Image.fromarray(img)

    @staticmethod
    def img_to_array(
        img_filename: str, 
        keep_alpha: bool = False,
    ) -> np.ndarray:
        """ [DEPRECATED] Method is inused & can be deleted in furure / Неиспользуемый метод, может быть удален в будущем.
        Return numpy.array directly from image file without lossy JPEG re-encoding.
        Возвращает массив numpy напрямую из файла изображения без повторного сжатия JPEG с потерями.

        :param img_filename: path to image file / путь к файлу изображения
        :param keep_alpha: if True, keeps RGBA mode when alpha channel is present; otherwise converts to RGB / если True, сохраняет режим RGBA при наличии альфа-канала; иначе конвертирует в RGB
        :return: numpy.array / массив numpy
        """
        with Image.open(img_filename) as img:
            if keep_alpha and img.mode in ('RGBA', 'LA', 'PA'):
                converted = img.convert('RGBA')
            elif img.mode in ('L', 'CMYK'):
                converted = img.copy()
            else:
                converted = img.convert('RGB')
            return np.array(converted)
    
    @staticmethod
    def get_rgb_matrix(
        image: np.ndarray,
        is_bgr: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return tuple of numpy.arrays for each color layer (R,G,B); only RGB/RGBA, not CMYK.
        Возвращает кортеж массивов numpy для каждого цветового слоя (R,G,B); только для RGB/RGBA, не для CMYK.
        
        Note: Assumes 3-channel (RGB/BGR) or 4-channel (RGBA/BGRA) input.
        Alpha channel is ignored. Do not pass CMYK arrays.
        Примечание: Ожидается 3-канальный (RGB/BGR) или 4-канальный (RGBA/BGRA) входной массив.
        Альфа-канал игнорируется. Не передавайте массивы CMYK.

        :param image: numpy.array of shape (H, W, 3) or (H, W, 4) / массив numpy формы (H, W, 3) или (H, W, 4)
        :param is_bgr: True if input image has BGR channel order (e.g., from OpenCV) / True, если входное изображение имеет порядок каналов BGR (например, из OpenCV)
        :return: tuple (R: numpy.array, G: numpy.array, B: numpy.array) / кортеж 2D-массивов (R, G, B)
        """
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(image).__name__}")
        
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            raise ValueError("Grayscale mode is not supported")
        
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(
                f"Expected 3D array with 3 or 4 channels (H, W, 3|4), got shape {image.shape}"
            )
        
        if is_bgr:
            return image[..., 2], image[..., 1], image[..., 0]
        
        return image[..., 0], image[..., 1], image[..., 2]
        
    @staticmethod
    def get_cmyk_matrix(
        image: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return tuple of numpy.arrays for each color layer (C,M,Y,K).
        Возвращает кортеж массивов numpy для каждого цветового слоя (C,M,Y,K).
        
        :param image: numpy.array of shape (H, W, 4) in CMYK format / массив numpy формы (H, W, 4) в формате CMYK
        :return: tuple (C: numpy.array, M: numpy.array, Y: numpy.array, K: numpy.array) / кортеж 2D-массивов (C, M, Y, K)
        """
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(image).__name__}")

        if image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(
                f"Expected 4-channel CMYK image with shape (H, W, 4), got {image.shape}"
            )
        
        return image[:, :, 0], image[:, :, 1], image[:, :, 2], image[:, :, 3]

    @classmethod
    def get_average_colorvalues(
        cls,
        color_layers: Sequence[np.ndarray], 
        mode: str = 'mean',
    ) -> List[int]:
        """Return average value for all pixels for each color layer.
        Возвращает усреднённое значение по всем пикселям для каждого цветового слоя.
        
        :param color_layers: sequence of 2D color layer numpy.arrays / последовательность 2D-массивов цветовых слоёв
        :param mode: 'mean' or 'median' / режим усреднения: 'mean' (среднее) или 'median' (медиана)
        :return: list of color layer's average values (0..255) / список средних значений для каждого слоя (0..255)
        """
        if mode not in cls.MODES:
            raise ValueError(f"Unsupported mode: '{mode}'. Expected one of {cls.MODES}")
        
        if mode == cls.MODES[1]:
            return cls.get_median_colorvalues(color_layers)
        
        return cls.get_mean_colorvalues(color_layers)

    @staticmethod
    def get_mean_colorvalues(
        color_layers: Sequence[np.ndarray]
    ) -> List[int]:
        """Return mean value for all pixels for each color layer.
        Возвращает среднее арифметическое значение по всем пикселям для каждого цветового слоя.
        
        :param color_layers: sequence of 2D color layer numpy.arrays / последовательность 2D-массивов цветовых слоёв
        :return: list of color layer's mean values (0..255) / список средних значений для каждого слоя (0..255)
        """
        out_layers: List[int] = []
        for layer in color_layers:
            arr = np.asarray(layer)
            if arr.ndim != 2:
                raise ValueError(f"Invalid shape {arr.shape}")
            if arr.size == 0: 
                raise ValueError("Empty color layer")
            
            mean_val = int(round(float(np.mean(arr))))
            out_layers.append(min(255, max(0, mean_val)))
        
        return out_layers

    @staticmethod
    def get_median_colorvalues(
        color_layers: Sequence[np.ndarray]
    ) -> List[int]:
        """Return median value for all pixels for each color layer.
        Возвращает медианное значение по всем пикселям для каждого цветового слоя.
        
        :param color_layers: sequence of 2D color layer numpy.arrays / последовательность 2D-массивов цветовых слоёв
        :return: list of color layer's median values (0..255) / список медианных значений для каждого слоя (0..255)
        """
        out_layers: List[int] = []
        for layer in color_layers:
            arr = np.asarray(layer)
            if arr.ndim != 2:
                raise ValueError(f"Invalid shape {arr.shape}")
            if arr.size == 0: 
                raise ValueError("Empty color layer")
                
            median_val = int(round(float(np.median(arr))))
            out_layers.append(min(255, max(0, median_val)))
        
        return out_layers

    @staticmethod
    def get_average_brightness(
        average_layer_values: Sequence[Union[int, float]], 
        color_space: str = 'RGB',
    ) -> int:
        """Return average image brightness in [0..100] range.
        Возвращает среднюю яркость изображения в диапазоне [0..100].

        :param average_layer_values: sequence of color layer's average values (0..255) / последовательность средних значений цветовых слоёв (0..255)
        :param color_space: 'RGB' or 'RGBA' (uses HSV Value channel), or 'CMYK' (uses inverse K / max ink) / цветовое пространство: 'RGB', 'RGBA' (канал Value модели HSV) или 'CMYK'
        :return: int: brightness in [0..100] range / целое число: яркость в диапазоне [0..100]
        """
        if not average_layer_values:
            return 0
        
        space = color_space.upper()
        
        if space not in ('RGB', 'RGBA', 'CMYK'):
            raise ValueError(f"Unsupported color space: {color_space}")
        
        if space == 'CMYK':
            if len(average_layer_values) < 4:
                raise ValueError("CMYK color space requires 4 layer values (C, M, Y, K)")
            c, m, y, k = [v / 255.0 for v in average_layer_values[:4]]
            # Convert CMYK back to RGB brightness equivalent: V = (1 - min(C, M, Y)) * (1 - K)
            v = (1.0 - min(c, m, y)) * (1.0 - k)
            return int(min(100, max(0, round(v * 100))))
        
        # Default RGB / RGBA mode: HSV Value = max(R, G, B) / 255 (alpha channel is ignored)
        if len(average_layer_values) < 3:
            raise ValueError("RGB requires at least 3 layer values (R, G, B)")
        brightness = round(max(average_layer_values[:3]) * 100 / 255)
        return int(min(100, max(0, brightness)))
        
    @staticmethod
    def _validate_and_normalize(
        image: np.ndarray, 
        expected_channels: int,
    ) -> np.ndarray:
        """Validate array and normalize values to float32 in [0.0, 1.0] range.
        Проверяет входной массив и нормализует значения к типу float32 в диапазоне [0.0, 1.0].
        
        :param image: input 3D numpy.ndarray / входной 3D-массив numpy
        :param expected_channels: required number of color channels / ожидаемое количество цветовых каналов
        :return: normalized float32 numpy.ndarray / нормализованный массив float32
        """
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(image).__name__}")

        if image.ndim != 3 or image.shape[2] != expected_channels:
            raise ValueError(
                f"Expected shape (H, W, {expected_channels}), got {image.shape}"
            )

        if np.issubdtype(image.dtype, np.integer):
            return np.clip(image, 0, 255).astype(np.float32) / 255.0
        if np.issubdtype(image.dtype, np.floating):
            return np.clip(image, 0.0, 1.0).astype(np.float32)

        raise TypeError(f"Unsupported dtype: {image.dtype}")

    @classmethod
    def rgb_to_cmyk(
        cls,
        image: np.ndarray, 
        is_bgr: bool = False,
    ) -> np.ndarray:
        """Convert RGB (or BGR) image to CMYK (uint8 [0, 255]).
        Конвертирует изображение из RGB (или BGR) в CMYK (uint8 [0, 255]).

        :param image: 3D numpy.ndarray of shape (H, W, 3) / 3D-массив numpy формы (H, W, 3)
        :param is_bgr: True if input image has BGR channel order (e.g., from OpenCV) / True, если каналы идут в порядке BGR (например, из OpenCV)
        :return: 3D numpy.ndarray of shape (H, W, 4) in CMYK format / 3D-массив numpy формы (H, W, 4) в формате CMYK
        """
        rgb = cls._validate_and_normalize(image, expected_channels=3)
        
        if is_bgr:
            b, g, r = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        else:
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        
        # Compute Key (Black) channel
        k = 1.0 - np.maximum.reduce([r, g, b])
        
        # Prevent division by zero for pure black pixels (where k == 1)
        denom = 1.0 - k
        safe_denom = np.where(denom == 0, 1.0, denom)
        
        c = (1.0 - r - k) / safe_denom
        m = (1.0 - g - k) / safe_denom
        y = (1.0 - b - k) / safe_denom
        
        black_mask = denom == 0
        c[black_mask] = 0.0
        m[black_mask] = 0.0
        y[black_mask] = 0.0
        
        return np.rint(np.stack([c, m, y, k], axis=-1) * 255.0).astype(np.uint8)

    @classmethod
    def cmyk_to_rgb(
        cls,
        image: np.ndarray,
        to_bgr: bool = False,
    ) -> np.ndarray:
        """Convert CMYK image to RGB (or BGR) (uint8 [0, 255]).
        Конвертирует изображение из CMYK в RGB (или BGR) (uint8 [0, 255]).

        :param image: 3D numpy.ndarray of shape (H, W, 4) / 3D-массив numpy формы (H, W, 4)
        :param to_bgr: True if output should have BGR channel order (for OpenCV) / True, если на выходе нужен порядок каналов BGR (для OpenCV)
        :return: 3D numpy.ndarray of shape (H, W, 3) in RGB/BGR format / 3D-массив numpy формы (H, W, 3) в формате RGB/BGR
        """
        cmyk = cls._validate_and_normalize(image, expected_channels=4)
        c, m, y, k = cmyk[..., 0], cmyk[..., 1], cmyk[..., 2], cmyk[..., 3]

        # Inverse formula: R = (1 - C) * (1 - K)
        inv_k = 1.0 - k
        r = (1.0 - c) * inv_k
        g = (1.0 - m) * inv_k
        b = (1.0 - y) * inv_k

        channels = [b, g, r] if to_bgr else [r, g, b]
        
        return np.rint(np.stack(channels, axis=-1) * 255.0).astype(np.uint8)
