##
## ColorTempFromRGB Frame Quality Checkup module
##
## Calculates blur index (Laplacian), pixelation level (using Sobel/Scharr filters or FFT), 
## digital noise level (using Immerker algorithm), luminance level and contrast
##
## https://github.com/greentracery/ColorTempFromRGB
##

import cv2
import numpy as np

def get_laplacian_blur_score(image: np.ndarray) -> np.float64:
    """
    Определяет индекс размытия с помощью дисперсии оператора Лапласа.
    
    Лапласиан определяет размытие через расчет дисперсии (разброса значений) 
    отклика оператора Лапласа. 
    У четкого кадра дисперсия высокая, у размытого — низкая .
    
    Идеальный кадр: Высокий Лапласиан (>100), низкий индекс пикселизации (<15%)
    Сжатый JPEG / Скриншот: Средний Лапласиан (>50), высокий индекс пикселизации (>40%)
    Расфокусированный / Смазанный: Низкий Лапласиан (<50)
    
    """
    # Переводим изображение в градации серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Вычисляем дисперсию Лапласиана
    laplacian = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    return laplacian

def get_tenengrad_blur_score(image: np.ndarray) -> np.float64:
    """
    Индекс размытия на основе метода Тененграда (Tenengrad). 
    Вычисляет сумму квадратов величин градиентов Собеля по X и Y 
    (предположительно дает корреляцию с фокусировкой)
    Используем для перепроверки при ложноотрицательном результате Лапласиана
    (слабый контраст, однородный фон, мягкие переходы)
    
    Изображение может считаться четким при tenengrad > 300
    Экспериментально:
    Для большинства изображений laplacian примерно равен tenengrad/10 
    """
    # Переводим изображение в градации серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Вычисляем индекс по методу Тененграда
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = np.mean(sobelx**2 + sobely**2)
    
    return tenengrad

def get_pixelation_score(image: np.ndarray, useScharrCore = False) -> np.float64:
    """
    Оценивает уровень пикселизации, используя фильтры Собеля 
    Фильтр Собеля определяет сильную пикселизацию за счет аномально высокой 
    концентрации строго вертикальных и горизонтальных границ в изображении.
    Фильтр Шарра (Scharr operator) — модифицированный фильтр Собеля, 
    использующий веса [3, 10, 3], дает более сильное сглаживание шума 
    перпендикулярно направлению дифференцирования.
    
    Идеальный кадр: Высокий Лапласиан (>100), низкий индекс пикселизации (<15%)
    Сжатый JPEG: Средний Лапласиан (>50), высокий индекс пикселизации (>40%)
    Расфокусированный / Смазанный: Низкий Лапласиан (<50)
    
    """
    # Переводим изображение в градации серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Получаем градиенты по X и Y
    if useScharrCore:
        filter_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        filter_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
    else:
        filter_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        filter_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # Считаем направление градиента в градусах (от 0 до 360)
    angles = cv2.phase(filter_x, filter_y, angleInDegrees=True)
    
    # Считаем силу (магнитуду) градиента, чтобы отсечь шум
    magnitude = cv2.magnitude(filter_x, filter_y)
    
    # Берем только значимые грани (где магнитуда выше среднего)
    strong_edges = magnitude > np.mean(magnitude)
    valid_angles = angles[strong_edges]
    
    # Приводим углы к диапазону 0-90 градусов для удобства анализа сетки
    orthogonal_angles = np.mod(valid_angles, 90)
    
    # Считаем процент граней, направленных строго по осям (около 0 или 90 градусов)
    # Допускаем погрешность в 2 градуса из-за шума округления
    threshold = 2
    pixelated_edges = np.sum((orthogonal_angles < threshold) | (orthogonal_angles > 90 - threshold))
    pixelation_score = (pixelated_edges / len(valid_angles)) * 100 if len(valid_angles) > 0 else 0
    
    return pixelation_score

def get_fft_pixelation_score(image: np.ndarray, threshold_sigma=3.45) -> np.float64:
    """
    Индекс пикселизации на основе FFT. Численная метрика, 
    отражающая степень выраженности блочной структуры (эффекта "low-res" или 
    артефактов сжатия) на изображении с помощью анализа частотного спектра.
    Математический смысл индекса заключается в отношении энергии искусственных 
    частотных пиков (вызванных регулярной сеткой «кубиков») к общей энергии 
    фонового спектра изображения.
    
    https://stackoverflow.com/questions/61922302/what-is-the-best-way-to-detect-if-an-image-is-pixelated
    
    threshold_sigma - чувствительность (при увеличении чувствительность падает)
    """
    # Переводим изображение в градации серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Приводим к квадрату для более удобного симметричного анализа частот
    h, w = gray.shape
    min_side = min(h, w)
    img = gray[:min_side, :min_side]

    # Выполняем двумерное быстрое преобразование Фурье (FFT)
    fft_complex = np.fft.fft2(img)

    # Сдвигаем низкие частоты (постоянную составляющую) в центр матрицы
    fft_shifted = np.fft.fftshift(fft_complex)

    # Считаем амплитудный спектр (логарифмируем для визуализации)
    magnitude_spectrum = np.abs(fft_shifted)
    magnitude_log = 20 * np.log(magnitude_spectrum + 1)

    # Поиск аномальных пиков (высоких частот сетки пикселизации)
    # Удаляем центральную область (низкие частоты общего контраста),
    # чтобы они не перекрывали пики от сетки пикселизации
    center = min_side // 2
    mask_radius = int(min_side * 0.05)  # Игнорируем центральные 5%
    y, x = np.ogrid[:min_side, :min_side]
    dist_from_center = np.sqrt((x - center) ** 2 + (y - center) ** 2)

    # Область анализа (все, что за пределами центрального круга)
    analysis_mask = dist_from_center >= mask_radius

    # Копируем спектр для анализа и обнуляем центр
    analysis_spectrum = magnitude_log.copy()
    analysis_spectrum[dist_from_center < mask_radius] = 0

    # Вычисляем среднее и стандартное отклонение оставшегося спектра
    mean_val = np.mean(analysis_spectrum[analysis_spectrum > 0])
    std_val = np.std(analysis_spectrum[analysis_spectrum > 0])

    # Порог: пик считается аномальным, если он превышает среднее на N стандартных отклонений
    peak_threshold = mean_val + threshold_sigma * std_val

    # Находим координаты всех пиков, прошедших порог
    peaks = analysis_spectrum > peak_threshold
    num_peaks = np.sum(peaks)

    # Условие пикселизации: если обнаружены яркие изолированные частотные пики
    # (обычно они симметрично расположены крестом или сеткой вокруг центра)
    is_pixelated = num_peaks > 4  # Минимум 4 симметричные точки

    # Расчет индекса пикселизации
    # Суммируем линейную энергию в точках пиков (не логарифмическую!)
    energy_peaks = np.sum(magnitude_spectrum[peaks])
    # Суммируем общую энергию в зоне анализа
    energy_total = np.sum(magnitude_spectrum[analysis_mask])

    # Индекс — это отношение энергии пиков к общей энергии
    # Если пиков нет или энергия равна 0, индекс равен 0
    if energy_total > 0 and num_peaks >= 4:
        pixelation_score = energy_peaks / energy_total
    else:
        pixelation_score = 0.0

    # Нормализуем индекс для удобства (умножаем на масштабный коэф.,
    # так как физически отношение редких точек к фону редко превышает 0.25)
    pixelation_score = min(pixelation_score * 5.0, 1.0) * 100 # х100 для одинакового диапазона [0..100] с результатом get_pixelation_score()
    
    return pixelation_score


def get_illumination_and_contrast(image: np.ndarray) -> tuple:
    """
    Вычисляет освещенность (среднюю яркость) и контраст внутри рамки лица.
    
    Перевод в пространство YCrCb изолирует яркость (канал Y) от цвета.
    Освещенность — это среднее значение яркости (Норма: 80 - 190).
    Контраст — среднеквадратичное (стандартное) отклонение яркости (Норма: > 35).
    
    """
    # Переводим в пространство YCrCb, где Y — это яркость
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y_channel = ycrcb[:, :, 0]
    
    # Считаем среднее значение и стандартное отклонение
    illumination = float(np.mean(y_channel))
    contrast = float(np.std(y_channel))
    
    return illumination, contrast

def get_noise_level(image: np.ndarray) -> np.float64:
    """
    Оценивает уровень цифрового шума и пикселизации по алгоритму Иммеркера.
    Алгоритм Иммеркера (John Immerkær, 1996 год) определяет уровень цифрового шума 
    на изображении путем вычисления дисперсии аддитивного белого гауссова шума 
    при помощи специального фиксированного ядра 3 × 3.
    
    σ < 1.0: Идеально чистое изображение (студийное фото, векторная графика).
    σ от 1.0 до 3.0: Естественный, едва заметный шум (хорошее дневное фото).
    σ от 3.0 до 7.0: Умеренный шум (съемка в помещении, вечернее фото). 
        Лапласиан на таких кадрах может ложно завышаться из-за ряби.
    σ > 8.0: Сильный цифровой шум (ночная съемка на телефон, высокое ISO). 
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Матрица Иммеркера для поиска шума
    kernel = np.array([[ 1, -2,  1],
                  [-2,  4, -2],
                  [ 1, -2,  1]])
    
    # Проводим двумерную свертку вручную (для независимости от scipy)
    # Используем встроенный фильтр OpenCV
    filtered = cv2.filter2D(gray, cv2.CV_64F, kernel)
    
    # Считаем сумму абсолютных отклонений, исключая границы кадра
    sigma = np.sum(np.abs(filtered[1:h-1, 1:w-1]))
    
    # Математическое масштабирование по формуле автора
    normalization = np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2))
    sigma = sigma * normalization
    
    return sigma
