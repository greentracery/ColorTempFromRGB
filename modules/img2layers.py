##
## ColorTempFromRGB IMG2Layers module
## - Get RGB (CMYK) matrix & average RGB (CMYK) values for frame/image
##
## https://github.com/greentracery/ColorTempFromRGB
##

from typing import List, Sequence, Tuple, Union
import numpy as np
from PIL import Image


class IMG2Layers:
    """Get R,G,B (C,M,Y,K) layers from image, calculate average color values & brightness.
    
    property: MODES: 'mean' or 'median'
    
    method: img_from_array: Return Pillow Image from numpy array
    method: img_to_array: Return numpy.array from image file
    method: get_rgb_matrix: Return tuple of numpy.arrays for each color layer (R,G,B)
    method: get_cmyk_matrix: Return tuple of numpy.arrays for each color layer (C,M,Y,K)
    method: get_average_colorvalues: Return average (mean or median) value for all pixels for each color layer
    method: get_mean_colorvalues: Return mean value for all pixels for each color layer
    method: get_median_colorvalues: Return median value for all pixels for each color layer
    method: get_average_brightness: Return average image brightness in [0..100] range
    """

    MODES = ('mean', 'median')

    @staticmethod
    def img_from_array(img: np.ndarray) -> Image.Image:
        """Return Pillow Image from numpy array.
        
        :param img: numpy.array
        :return: Pillow Image
        """
        return Image.fromarray(img)

    @staticmethod
    def img_to_array(img_filename: str, keep_alpha: bool = False) -> np.ndarray:
        """Return numpy.array directly from image file without lossy JPEG re-encoding.

        :param img_filename: path to image file
        :param keep_alpha: if True, keeps RGBA mode when alpha channel is present; otherwise converts to RGB
        :return: numpy.array
        """
        with Image.open(img_filename) as img:
            if keep_alpha and img.mode in ('RGBA', 'LA', 'PA'):
                converted = img.convert('RGBA')
            elif img.mode == 'L':
                # Preserve grayscale mode so downstream checks for 'L' continue to work as expected
                converted = img.copy()
            else:
                converted = img.convert('RGB')
            return np.array(converted)

    def get_rgb_matrix(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return tuple of numpy.arrays for each color layer (R,G,B); only RGB/RGBA, not CMYK
        
        :param image: numpy.array of shape (H, W, 3) or (H, W, 4)
        :return: tuple (R: numpy.array, G: numpy.array, B: numpy.array)
        """
        if not isinstance(image, np.ndarray):
            raise TypeError("Expected numpy.ndarray, got {}".format(type(image).__name__))
        
        if image.ndim == 2:
            raise ValueError("Grayscale mode")
        
        if image.ndim == 3:
            channels = image.shape[2]
            if channels == 1:
                raise ValueError("Grayscale mode")
            if channels in (3, 4):
                # Fast zero-copy slicing for standard RGB / RGBA numpy arrays
                self.height, self.width = image.shape[:2]
                return image[:, :, 0], image[:, :, 1], image[:, :, 2]
        
        # Fallback through Pillow for uncommon layouts (e.g., 2-channel LA arrays)
        img = self.img_from_array(image)
        self.width, self.height = img.size
        if img.mode == 'L':
            raise ValueError("Grayscale mode")
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        red, green, blue = img.split()
        return np.array(red), np.array(green), np.array(blue)

    def get_cmyk_matrix(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return tuple of numpy.arrays for each color layer (C,M,Y,K).
        
        :param image: numpy.array
        :return: tuple (C: numpy.array, M: numpy.array, Y: numpy.array, K: numpy.array)
        """
        if not isinstance(image, np.ndarray):
            raise TypeError("Expected numpy.ndarray, got {}".format(type(image).__name__))
        
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            raise ValueError("Grayscale mode")
        
        img = self.img_from_array(image)
        if img.mode == 'L':
            raise ValueError("Grayscale mode")
        
        if img.mode != 'CMYK':
            img = img.convert('CMYK')
        
        cyan, magenta, yellow, black = img.split()
        return np.array(cyan), np.array(magenta), np.array(yellow), np.array(black)

    def get_average_colorvalues(
        self, color_layers: Sequence[np.ndarray], mode: str = 'mean'
    ) -> List[int]:
        """Return average value for all pixels for each color layer.
        
        :param color_layers: sequence of 2D color layer numpy.arrays
        :param mode: 'mean' or 'median'
        :return: list of color layer's average values (0..255)
        """
        if mode not in self.MODES:
            mode = self.MODES[0]  # default == 'mean'
        
        if mode == self.MODES[1]:
            return self.get_median_colorvalues(color_layers)
        
        return self.get_mean_colorvalues(color_layers)

    @staticmethod
    def get_mean_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]:
        """Return mean value for all pixels for each color layer.
        
        :param color_layers: sequence of 2D color layer numpy.arrays
        :return: list of color layer's mean values (0..255)
        """
        out_layers: List[int] = []
        for layer in color_layers:
            arr = np.asarray(layer)
            if arr.ndim != 2:
                raise ValueError("Invalid shape {}".format(arr.shape))
            if arr.size == 0: 
                raise ValueError("Empty color layer")
            
            mean_val = int(round(float(np.mean(arr))))
            out_layers.append(min(255, max(0, mean_val)))
        
        return out_layers

    @staticmethod
    def get_median_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]:
        """Return median value for all pixels for each color layer.
        
        :param color_layers: sequence of 2D color layer numpy.arrays
        :return: list of color layer's median values (0..255)
        """
        out_layers: List[int] = []
        for layer in color_layers:
            arr = np.asarray(layer)
            if arr.ndim != 2:
                raise ValueError("Invalid shape {}".format(arr.shape))
            if arr.size == 0: 
                raise ValueError("Empty color layer")
                
            median_val = int(round(float(np.median(arr))))
            out_layers.append(min(255, max(0, median_val)))
        
        return out_layers

    @staticmethod
    def get_average_brightness(
        average_layer_values: Sequence[Union[int, float]], color_space: str = 'RGB'
    ) -> int:
        """Return average image brightness in [0..100] range.

        :param average_layer_values: sequence of color layer's average values (0..255)
        :param color_space: 'RGB' or 'RGBA' (uses HSV Value channel), or 'CMYK' (uses inverse K / max ink)
        :return: int: brightness in [0..100] range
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
        brightness = round(max(average_layer_values[:3]) * 100 / 255) # Slice first 3 channels (RGB) to ignore alpha if present
        return int(min(100, max(0, brightness)))
        
