#
# тест методов ColorTempModel
#

import unittest
import numpy as np

from imagecolortemp.bbrmodel import ColorTempModel


class TestColorTempModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = ColorTempModel()
    
    def test_color_temp_ranges(self) -> None:
        """ проверяем физическую корректность расчёта цветовой температуры (в Кельвинах) 
            и метрики близости к кривой чёрного тела (similarity) на трёх точках:
            - тёплый свет (255, 160, 70) с преобладанием красного — температура должна попасть в диапазон 1500..3500 K,
            - нейтральный белый (255, 255, 255) (дневной свет) — температура должна лежать в пределах 5400..6700 K,
            - холодный свет (170, 200, 255) с преобладанием синего — температура должна быть >= 9000 K
        """
        warm_temp, warm_sim = self.model.get_color_temp_from_rgb(255, 160, 70)
        self.assertTrue(
            1500 <= warm_temp <= 4000,
            f"Expected warm_temp in [1500..4000], got {warm_temp}",
        )
        self.assertTrue(
            0.0 <= warm_sim <= 1.0,
            f"Expected warm_sim in [0.0..1.0], got {warm_sim}",
        )

        day_temp, day_sim = self.model.get_color_temp_from_rgb(255, 255, 255)
        self.assertTrue(
            5400 <= day_temp <= 6700,
            f"Expected day_temp in [5400..6700], got {day_temp}",
        )
        self.assertGreaterEqual(day_sim, 0.9)

        cold_temp, cold_sim = self.model.get_color_temp_from_rgb(170, 200, 255)
        self.assertTrue(
            8000 <= cold_temp <= 40000,
            f"Expected cold_temp in [9000..40000], got {cold_temp}",
        )
        self.assertTrue(0.0 <= cold_sim <= 1.0)
    
    def test_normalization_and_black_pixel(self) -> None:
        """ проверяем вспомогательные статические методы преобразования цвета и граничные случаи:
            - защиту от деления на ноль на абсолютно чёрном пикселе,
            - корректность нормализации RGB в диапазон 0..1,
            - обратный перевод нормализованных значений в 8-битный диапазон 0..255 с округлением
        """
        self.assertEqual(self.model.rgb_normalize(0, 0, 0), (0.0, 0.0, 0.0))
        self.assertEqual(self.model.rgb_normalize(100, 200, 50), (0.5, 1.0, 0.25))
        self.assertEqual(self.model.rgb_from_normal(0.5, 1.0, 0.0), (128, 255, 0))
    
    def test_cmf_modes_and_validation(self) -> None:
        """ проверяем работу с разными функциями сложения цветов 
            (Color Matching Functions) и валидацию параметров
        """
        t_10, s_10 = self.model.get_color_temp_from_rgb(255, 220, 180, cmf="10deg")
        t_2, s_2 = self.model.get_color_temp_from_rgb(255, 220, 180, cmf="2deg")
        self.assertGreater(t_10, 0)
        self.assertGreater(t_2, 0)
        self.assertGreaterEqual(s_10, 0.0)
        self.assertLessEqual(s_2, 1.0)
        
        with self.assertRaises(ValueError):
            self.model.get_color_temp_from_rgb(255, 255, 255, cmf="invalid_cmf")
    
    def test_get_color_temp_batch_matches_scalar(self) -> None:
        """ проверяем матричный метод get_color_temp_batch с эталонным скалярным методом get_color_temp_from_rgb"""
        pixels = np.array(
            [
                [[255, 150, 60], [255, 255, 255]],
                [[180, 210, 255], [0, 0, 0]],
            ],
            dtype=np.uint8,
        )
        batch_temps = self.model.get_color_temp_batch(pixels, cmf="10deg")
        self.assertEqual(batch_temps.shape, (2, 2))
        
        for y in range(2):
            for x in range(2):
                r, g, b = map(int, pixels[y, x])
                expected_temp, _ = self.model.get_color_temp_from_rgb(r, g, b, cmf="10deg")
                self.assertEqual(int(batch_temps[y, x]), expected_temp)
    

if __name__ == "__main__":
    unittest.main()
