#
# тест методов IMG2Layers
#

import os
import tempfile
import unittest
import numpy as np

from imagecolortemp.img2layers import IMG2Layers


class TestIMG2Layers(unittest.TestCase):
    def setUp(self) -> None:
        self.helper = IMG2Layers()

    def test_get_rgb_matrix_and_bgr_support(self) -> None:
        """ проверяет оба порядка каналов (is_bgr=False и is_bgr=True) """
        rgb = np.zeros((10, 20, 3), dtype=np.uint8)
        rgb[:, :, 0] = 10   # R
        rgb[:, :, 1] = 20   # G
        rgb[:, :, 2] = 30   # B

        r, g, b = self.helper.get_rgb_matrix(rgb, is_bgr=False)
        self.assertEqual(r.shape, (10, 20))
        self.assertTrue(np.all(r == 10))
        self.assertTrue(np.all(g == 20))
        self.assertTrue(np.all(b == 30))

        # Проверка порядка каналов BGR (OpenCV)
        r_bgr, g_bgr, b_bgr = self.helper.get_rgb_matrix(rgb, is_bgr=True)
        self.assertTrue(np.all(r_bgr == 30))
        self.assertTrue(np.all(g_bgr == 20))
        self.assertTrue(np.all(b_bgr == 10))

        # Grayscale должен вызывать ValueError
        gray = np.zeros((10, 20), dtype=np.uint8)
        with self.assertRaises(ValueError):
            self.helper.get_rgb_matrix(gray)

    def test_get_cmyk_matrix(self) -> None:
        """ проверяет разделение 4-канального CMYK-массива (H, W, 4) на слои 
            и выброс ValueError на 3-канальном RGB и grayscale 
        """
        # Прямое разделение 4-канального CMYK-массива на слои
        cmyk = np.zeros((8, 12, 4), dtype=np.uint8)
        cmyk[:, :, 0] = 10   # C
        cmyk[:, :, 1] = 50   # M
        cmyk[:, :, 2] = 100  # Y
        cmyk[:, :, 3] = 200  # K

        c, m, y, k = self.helper.get_cmyk_matrix(cmyk)
        self.assertEqual(c.shape, (8, 12))
        self.assertEqual(m.shape, (8, 12))
        self.assertEqual(y.shape, (8, 12))
        self.assertEqual(k.shape, (8, 12))
        self.assertTrue(np.all(c == 10))
        self.assertTrue(np.all(m == 50))
        self.assertTrue(np.all(y == 100))
        self.assertTrue(np.all(k == 200))

        # Ошибка при передаче 3-канального массива или grayscale
        rgb = np.zeros((8, 12, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            self.helper.get_cmyk_matrix(rgb)

        gray = np.zeros((8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            self.helper.get_cmyk_matrix(gray)

    def test_rgb_to_cmyk_and_back(self) -> None:
        """ проверяет векторизованную конвертацию rgb_to_cmyk (включая защиту от деления на ноль на чёрном цвете) 
            и обратный перевод cmyk_to_rgb в форматы RGB и BGR 
        """
        # Чисто красный (255, 0, 0) -> CMYK (0, 255, 255, 0)
        red_rgb = np.full((6, 6, 3), [255, 0, 0], dtype=np.uint8)
        cmyk = self.helper.rgb_to_cmyk(red_rgb, is_bgr=False)
        self.assertEqual(cmyk.shape, (6, 6, 4))
        self.assertTrue(np.all(cmyk[0, 0] == [0, 255, 255, 0]))

        # Чисто черный (0, 0, 0) -> CMYK (0, 0, 0, 255) без деления на ноль
        black_rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        black_cmyk = self.helper.rgb_to_cmyk(black_rgb)
        self.assertTrue(np.all(black_cmyk[0, 0] == [0, 0, 0, 255]))

        # Обратная конвертация CMYK -> RGB и CMYK -> BGR
        restored_rgb = self.helper.cmyk_to_rgb(cmyk, to_bgr=False)
        restored_bgr = self.helper.cmyk_to_rgb(cmyk, to_bgr=True)
        self.assertEqual(restored_rgb.shape, (6, 6, 3))
        self.assertTrue(np.all(restored_rgb[0, 0] == [255, 0, 0]))
        self.assertTrue(np.all(restored_bgr[0, 0] == [0, 0, 255]))

    def test_mean_vs_median_with_outliers(self) -> None:
        """ проверяет разницу между средним (mean) и медианой (median) при наличии "битых" пикселей (выбросов): 
            медиана должна игнорировать единичный выброс, а среднее — сдвигаться
        """
        layer = np.full((10, 10), 100, dtype=np.uint8)
        layer[0, 0] = 255

        mean_vals = self.helper.get_average_colorvalues([layer, layer, layer], mode="mean")
        median_vals = self.helper.get_average_colorvalues([layer, layer, layer], mode="median")

        self.assertEqual(median_vals, [100, 100, 100])
        self.assertEqual(mean_vals, [102, 102, 102])

        # Проверка выброса ValueError при неверном mode
        with self.assertRaises(ValueError):
            self.helper.get_average_colorvalues([layer, layer, layer], mode="invalid_mode")

    def test_get_average_brightness(self) -> None:
        """ проверяет расчёт общей яркости в шкале 0..100 для моделей RGB, RGBA 
            (проверяя, что прозрачность альфа-канала не искажает яркость) и CMYK 
        """
        self.assertEqual(self.helper.get_average_brightness([255, 128, 0], color_space="RGB"), 100)
        self.assertEqual(
            self.helper.get_average_brightness([255, 128, 0, 0], color_space="RGBA"), 100
        )
        self.assertEqual(self.helper.get_average_brightness([0, 0, 0], color_space="RGB"), 0)

        self.assertEqual(
            self.helper.get_average_brightness([0, 0, 0, 255], color_space="CMYK"), 0
        )
        self.assertEqual(
            self.helper.get_average_brightness([0, 0, 0, 0], color_space="CMYK"), 100
        )

    def test_img_to_array_roundtrip(self) -> None:
        """ проверяет полный цикл сохранения и чтения файла с диска в PNG 
            для deprecated-метода img_to_array и img_from_array
        """
        original = np.full((16, 16, 4), [50, 100, 150, 128], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "sample.png")
            self.helper.img_from_array(original).save(img_path)

            loaded_rgb = self.helper.img_to_array(img_path, keep_alpha=False)
            loaded_rgba = self.helper.img_to_array(img_path, keep_alpha=True)

            self.assertEqual(loaded_rgb.shape, (16, 16, 3))
            self.assertEqual(loaded_rgba.shape, (16, 16, 4))
            self.assertTrue(np.array_equal(loaded_rgba, original))


if __name__ == "__main__":
    unittest.main()

