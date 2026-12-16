##
## ColorTempFromRGB blackbody radiation model
## - Convert RGB color values to color temperature (K)
##
## https://github.com/greentracery/ColorTempFromRGB
##
## Based on Mitchell Charity's blackbody data model
## See also http://www.vendian.org/mncharity/dir3/blackbody/UnstableURLs/bbr_color.html
## Fields:
##  K     temperature (K)
##  CMF   {" 2deg","10deg"}
##          either CIE 1931  2 degree CMFs with Judd Vos corrections
##              or CIE 1964 10 degree CMFs
##  x y   chromaticity coordinates
##  P     power in semi-arbitrary units
##  R G B {0-1}, normalized, mapped to gamut, logrithmic
##        (sRGB primaries and gamma correction)
##  r g b {0-255}
##  #rgb  {00-ff}
##

import math
import os
from typing import Dict, Iterable, List, Optional, Tuple, Union
import numpy as np

Number = Union[int, float]


class ColorTempModel:
    """Blackbody radiation data model (Based on Mitchell Charity's blackbody data model),
    that links parameters such as:
    - temperature (K)
    - R G B, normalized, mapped to gamut, logarithmic (sRGB primaries and gamma correction)
    - r g b (0-255)
    - CIE 1931 2 degree color matching functions (CIE, 1932) with Judd-Vos corrections.
    - or CIE 1964 10 degree color matching functions
    """

    data_model_file = r'bbr_color.txt'

    # Normalized RGB colors form a unit 3D cube with coordinates in [0, 1]^3.
    # The maximum possible Euclidean distance between any two points in this cube
    # is the length of its main space diagonal (e.g., from black [0, 0, 0] to white [1, 1, 1]):
    # sqrt((1 - 0)^2 + (1 - 0)^2 + (1 - 0)^2) = sqrt(3) ≈ 1.732.
    # Dividing by this constant normalizes the distance strictly into the [0.0, 1.0] range.
    _MAX_RGB_DISTANCE = math.sqrt(3)

    def __init__(self, data_path: Optional[str] = None):
        if data_path is None:
            data_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'data', self.data_model_file
            )

        raw_data: Dict[str, Dict[str, List]] = {}

        with open(data_path, 'r', encoding='utf-8') as file:
            for line in file:
                stripped = line.strip()
                # Skip empty lines and comment headers
                if not stripped or stripped.startswith('#'):
                    continue

                parts = stripped.split()
                # Expected columns in bbr_color.txt:
                # [0]=K, [1]="K", [2]=CMF, [3]=x, [4]=y, [5]=P, [6]=R, [7]=G, [8]=B, [9]=r, [10]=g, [11]=b, [12]=#rgb
                if len(parts) < 8:
                    continue

                try:
                    temp_k = int(parts[0])
                    cmf = parts[2]
                    rn = float(parts[6])
                    gn = float(parts[7])
                    bn = float(parts[8])
                except ValueError:
                    # Skip any non-data text lines that don't start with '#'
                    continue

                if cmf not in raw_data:
                    raw_data[cmf] = {'temps': [], 'rgb_norm': []}

                raw_data[cmf]['temps'].append(temp_k)
                raw_data[cmf]['rgb_norm'].append([rn, gn, bn])

        if not raw_data:
            raise ValueError("No valid blackbody data found in file: {}".format(data_path))

        self.temps: Dict[str, np.ndarray] = {}
        self.rgb_norm_matrix: Dict[str, np.ndarray] = {}

        for cmf, values in raw_data.items():
            self.temps[cmf] = np.array(values['temps'], dtype=np.int32)
            self.rgb_norm_matrix[cmf] = np.array(values['rgb_norm'], dtype=np.float64)

    def _validate_cmf(self, cmf: str) -> None:
        if cmf not in self.temps:
            available = ', '.join("'{}'".format(k) for k in self.temps.keys())
            raise ValueError("Unknown CMF: '{}'. Available values: {}".format(cmf, available))

    def get_color_temp_from_rgbn(
        self, rn: float, gn: float, bn: float, cmf: str = '10deg'
    ) -> Tuple[int, float]:
        """Return nearest color temperature for RGB (normalized) using blackbody data model.

        :param rn: Red value (normalized 0..1)
        :param gn: Green value (normalized 0..1)
        :param bn: Blue value (normalized 0..1)
        :param cmf: Color matching function ('10deg', '2deg')
        :return: tuple (color temperature (K), similarity (0..1))
        """
        self._validate_cmf(cmf)

        target = np.array([rn, gn, bn], dtype=np.float64)
        distances = np.linalg.norm(self.rgb_norm_matrix[cmf] - target, axis=1)

        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])

        similarity = max(0.0, round(1.0 - (min_dist / self._MAX_RGB_DISTANCE), 2))

        return int(self.temps[cmf][min_idx]), similarity

    def get_color_temp_from_rgb(
        self, r: int, g: int, b: int, cmf: str = '10deg'
    ) -> Tuple[int, float]:
        """Return nearest color temperature for RGB (0..255) using blackbody data model.

        :param r: Red value (0..255)
        :param g: Green value (0..255)
        :param b: Blue value (0..255)
        :param cmf: Color matching function ('10deg', '2deg')
        :return: tuple (color temperature (K), similarity (0..1))
        """
        rn, gn, bn = self.rgb_normalize(r, g, b)
        return self.get_color_temp_from_rgbn(rn, gn, bn, cmf)

    def get_color_temp_batch(
        self, rgb_array: np.ndarray, cmf: str = '10deg', is_normalized: bool = False
    ) -> np.ndarray:
        """Return nearest color temperatures for an array of RGB values of shape (..., 3).

        :param rgb_array: NumPy array of shape (N, 3) or image (H, W, 3)
        :param cmf: Color matching function ('10deg', '2deg')
        :param is_normalized: Set True if input values are already in 0..1 range
        :return: NumPy array of color temperatures (K) with shape matching rgb_array.shape[:-1]
        """
        self._validate_cmf(cmf)

        original_shape = rgb_array.shape[:-1]
        pixels = rgb_array.reshape(-1, 3).astype(np.float64)

        if not is_normalized:
            max_vals = np.max(pixels, axis=1, keepdims=True)
            pixels = np.divide(pixels, max_vals, out=np.zeros_like(pixels), where=max_vals != 0)

        model = self.rgb_norm_matrix[cmf]
        dists_sq = (
            np.sum(pixels ** 2, axis=1, keepdims=True)
            + np.sum(model ** 2, axis=1)
            - 2 * (pixels @ model.T)
        )

        min_indices = np.argmin(dists_sq, axis=1)
        result_temps = self.temps[cmf][min_indices]

        return result_temps.reshape(original_shape)

    @staticmethod
    def closest_number(
        numbers: Optional[Iterable[Number]], target: Number
    ) -> Optional[Number]:
        """Return number from sequence, closest to target.

        :param numbers: sequence or iterable of numbers
        :param target: target number
        :return: int | float | None
        """
        if numbers is None:
            return None
        nums = list(numbers)
        if not nums:
            return None
        return min(nums, key=lambda x: abs(x - target))

    @staticmethod
    def rgb_normalize(r: float, g: float, b: float) -> Tuple[float, float, float]:
        """Return normalized values for R, G, B (0..1)."""
        max_value = max(r, g, b)
        if max_value == 0:
            return 0.0, 0.0, 0.0

        k = 1.0 / max_value
        return round(r * k, 4), round(g * k, 4), round(b * k, 4)

    @staticmethod
    def rgb_from_normal(rn: float, gn: float, bn: float) -> Tuple[int, int, int]:
        """Return R, G, B values (0..255) from normalized (0..1)."""
        max_val = 255
        r = min(max_val, max(0, round(max_val * rn)))
        g = min(max_val, max(0, round(max_val * gn)))
        b = min(max_val, max(0, round(max_val * bn)))
        return r, g, b

    # Backward compatibility aliases
    getColorTempFromRGB = get_color_temp_from_rgb
    getColorTempFromRGBN = get_color_temp_from_rgbn
