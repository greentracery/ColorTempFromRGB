##
## ColorTempFromRGB Frame Quality Checkup module
##
## Calculates blur index (Laplacian & Tenengrad), pixelation level (using Sobel/Scharr filters or FFT),
## digital noise level (using Immerkaer algorithm), luminance level, contrast,
## and overall composite Image Quality Assessment (IQA) score.
##
## https://github.com/greentracery/ColorTempFromRGB
##

from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


def _to_gray(image: np.ndarray, is_rgb: bool = True) -> np.ndarray:
    """Safely convert RGB, BGR, RGBA, BGRA, or 2D grayscale image to 2D grayscale array.

    :param image: input image as numpy.ndarray
    :param is_rgb: True if input 3/4-channel image is in RGB(A) order, False if BGR(A)
    :return: 2D grayscale numpy.ndarray
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty numpy.ndarray")

    if image.ndim == 2:
        return image

    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return image[:, :, 0]
        if channels == 3:
            code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
            return cv2.cvtColor(image, code)
        if channels == 4:
            code = cv2.COLOR_RGBA2GRAY if is_rgb else cv2.COLOR_BGRA2GRAY
            return cv2.cvtColor(image, code)

    raise ValueError("Unsupported image shape: {}".format(image.shape))


def get_laplacian_blur_score(image: np.ndarray, is_rgb: bool = True) -> float:
    """
    Определяет индекс размытия с помощью дисперсии оператора Лапласа.

    Лапласиан определяет размытие через расчет дисперсии (разброса значений)
    отклика оператора Лапласа.
    У четкого кадра дисперсия высокая, у размытого — низкая.

    Идеальный кадр: Высокий Лапласиан (>100), низкий индекс пикселизации (<15%)
    Сжатый JPEG / Скриншот: Средний Лапласиан (>50), высокий индекс пикселизации (>40%)
    Расфокусированный / Смазанный: Низкий Лапласиан (<50)

    :param image: входное изображение (numpy.ndarray)
    :param is_rgb: True для формата RGB (по умолчанию в проекте), False для OpenCV BGR
    :return: float индекс резкости
    """
    gray = _to_gray(image, is_rgb=is_rgb)
    laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return laplacian


def get_tenengrad_blur_score(image: np.ndarray, is_rgb: bool = True) -> float:
    """
    Индекс размытия на основе метода Тененграда (Tenengrad).
    Вычисляет среднее квадратов величин градиентов Собеля по X и Y.
    Используется для перепроверки при ложноотрицательном результате Лапласиана
    (слабый контраст, однородный фон, мягкие переходы).

    Изображение может считаться четким при tenengrad > 300.
    Экспериментально: для большинства изображений laplacian примерно равен tenengrad / 10.

    :param image: входное изображение (numpy.ndarray)
    :param is_rgb: True для формата RGB, False для OpenCV BGR
    :return: float индекс Тененграда
    """
    gray = _to_gray(image, is_rgb=is_rgb)

    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(sobelx ** 2 + sobely ** 2))

    return tenengrad


def get_pixelation_score(
    image: np.ndarray, useScharrCore: bool = False, is_rgb: bool = True
) -> float:
    """
    Оценивает уровень пикселизации (0..100%), используя фильтры Собеля или Шарра.
    Определяет пикселизацию за счет аномально высокой концентрации строго
    вертикальных и горизонтальных границ в изображении.

    Идеальный кадр: Высокий Лапласиан (>100), низкий индекс пикселизации (<15%)
    Сжатый JPEG: Средний Лапласиан (>50), высокий индекс пикселизации (>40%)
    Расфокусированный / Смазанный: Низкий Лапласиан (<50)

    :param image: входное изображение (numpy.ndarray)
    :param useScharrCore: использовать ядро Шарра вместо Собеля
    :param is_rgb: True для формата RGB, False для OpenCV BGR
    :return: float процент пикселизации в диапазоне [0.0 .. 100.0]
    """
    gray = _to_gray(image, is_rgb=is_rgb)

    if useScharrCore:
        filter_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        filter_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
    else:
        filter_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        filter_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(filter_x, filter_y)
    mean_mag = float(np.mean(magnitude))
    if mean_mag == 0.0:
        return 0.0

    # Отбираем только значимые грани (магнитуда выше среднего) ДО расчета углов
    strong_edges = magnitude > mean_mag
    fx_valid = filter_x[strong_edges]
    fy_valid = filter_y[strong_edges]

    if fx_valid.size == 0:
        return 0.0

    # Считаем углы в градусах только для сильных границ (в 3-5 раз быстрее cv2.phase по всему кадру)
    valid_angles = np.degrees(np.arctan2(fy_valid, fx_valid)) % 360.0

    # Приводим углы к диапазону 0..90 градусов для анализа ортогональной сетки
    orthogonal_angles = np.mod(valid_angles, 90.0)

    threshold = 2.0
    pixelated_edges = np.sum(
        (orthogonal_angles < threshold) | (orthogonal_angles > 90.0 - threshold)
    )
    pixelation_score = float((pixelated_edges / valid_angles.size) * 100.0)

    return pixelation_score


def get_fft_pixelation_score(
    image: np.ndarray, threshold_sigma: float = 4.0, is_rgb: bool = True
) -> float:
    """
    Индекс пикселизации на основе 2D FFT (0..100%).
    Отражает степень выраженности регулярной блочной структуры (артефактов сжатия
    или эффекта low-res) с помощью анализа частотного спектра по всему кадру.
    https://stackoverflow.com/questions/61922302/what-is-the-best-way-to-detect-if-an-image-is-pixelated
    Использует окно Ханна для подавления краевых эффектов и локальный поиск
    периодических пиков (гармоник блочной структуры).
    
    :param image: входное изображение (numpy.ndarray)
    :param threshold_sigma: чувствительность (при увеличении чувствительность падает)
    :param is_rgb: True для формата RGB, False для OpenCV BGR
    :return: float индекс пикселизации в диапазоне [0.0 .. 100.0]
    """
    gray = _to_gray(image, is_rgb=is_rgb).astype(np.float64)
    h, w = gray.shape

    if h < 16 or w < 16:
        return 0.0

    # Убираем постоянную составляющую (среднюю яркость) и применяем 2D окно Ханна,
    # чтобы стык противоположных краев кадра не создавал ложный крест в спектре
    gray_centered = gray - np.mean(gray)
    win_y = np.hanning(h)
    win_x = np.hanning(w)
    window_2d = np.outer(win_y, win_x)
    windowed_image = gray_centered * window_2d

    # 2D БПФ и логарифмический спектр мощности
    fft_shifted = np.fft.fftshift(np.fft.fft2(windowed_image))
    magnitude_log = np.log1p(np.abs(fft_shifted))

    # Вычитаем сглаженный фон спектра (High-pass фильтрация спектра),
    # чтобы выделить только острые изолированные пики (гармоники сетки),
    # а не плавные спады энергий от обычных объектов
    local_bg = cv2.GaussianBlur(magnitude_log, (0, 0), sigmaX=3.0, sigmaY=3.0)
    peak_prominence = magnitude_log - local_bg

    # Маска: исключаем центральные низкие частоты (10%) и узкую полосу вдоль главных осей
    cy, cx = h // 2, w // 2
    ry, rx = max(2.0, h * 0.10), max(2.0, w * 0.10)
    y, x = np.ogrid[:h, :w]

    ellipse_mask = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 >= 1.0
    # Подавляем остаточный крест строго по осям (шириной ±2 пикселя)
    axes_mask = (np.abs(x - cx) > 2) & (np.abs(y - cy) > 2)
    analysis_mask = ellipse_mask & axes_mask

    valid_prominence = peak_prominence[analysis_mask]
    if valid_prominence.size == 0:
        return 0.0

    std_val = float(np.std(valid_prominence))
    if std_val == 0.0:
        return 0.0

    mean_val = float(np.mean(valid_prominence))
    peak_threshold = mean_val + threshold_sigma * std_val

    # Находим изолированные пики, торчащие над локальным фоном спектра
    peaks = analysis_mask & (peak_prominence > peak_threshold)
    num_peaks = int(np.sum(peaks))

    # Регулярная блочная сетка дает как минимум 4-8 симметричных гармоник
    if num_peaks < 4:
        return 0.0

    # Оцениваем среднюю выраженность (превышение над порогом) и количество гармоник
    # На обычных фото num_peaks ~ 0..3, при сильной пикселизации/JPEG-сетке — десятки и сотни
    excess = peak_prominence[peaks] - peak_threshold
    peak_strength = float(np.mean(excess) / std_val)

    # Комбинируем плотность гармоник и их контрастность в шкалу 0..100%
    density_score = min(num_peaks / 40.0, 1.0)
    strength_score = min(peak_strength / 3.0, 1.0)

    pixelation_score = float((0.6 * density_score + 0.4 * strength_score) * 100.0)
    return round(min(100.0, max(0.0, pixelation_score)), 2)

def get_illumination_and_contrast(
    image: np.ndarray, is_rgb: bool = True
) -> Tuple[float, float]:
    """
    Вычисляет освещенность (среднюю яркость) и контраст кадра.

    Перевод в пространство YCrCb изолирует яркость (канал Y) от цвета.
    Освещенность — среднее значение яркости (Норма: 80 - 190).
    Контраст — среднеквадратичное отклонение яркости (Норма: > 35).

    :param image: входное изображение (numpy.ndarray)
    :param is_rgb: True для формата RGB, False для OpenCV BGR
    :return: tuple (illumination, contrast)
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty numpy.ndarray")

    if image.ndim == 2:
        y_channel = image
    elif image.ndim == 3 and image.shape[2] == 1:
        y_channel = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        if image.shape[2] == 4:
            bgr_or_rgb = image[:, :, :3]
        else:
            bgr_or_rgb = image
        code = cv2.COLOR_RGB2YCrCb if is_rgb else cv2.COLOR_BGR2YCrCb
        ycrcb = cv2.cvtColor(bgr_or_rgb, code)
        y_channel = ycrcb[:, :, 0]
    else:
        raise ValueError("Unsupported image shape: {}".format(image.shape))

    illumination = float(np.mean(y_channel))
    contrast = float(np.std(y_channel))

    return illumination, contrast


def get_noise_level(image: np.ndarray, is_rgb: bool = True) -> float:
    """
    Оценивает уровень цифрового шума по алгоритму Иммеркера (John Immerkær, 1996).
    Определяет СКО аддитивного белого гауссова шума при помощи ядра 3 x 3.

    sigma < 1.0: Идеально чистое изображение (студийное фото, векторная графика).
    sigma 1.0..3.0: Естественный, едва заметный шум (хорошее дневное фото).
    sigma 3.0..7.0: Умеренный шум (съемка в помещении, вечернее фото).
    sigma > 8.0: Сильный цифровой шум (ночная съемка, высокое ISO).

    :param image: входное изображение (numpy.ndarray)
    :param is_rgb: True для формата RGB, False для OpenCV BGR
    :return: float оценка уровня шума (sigma)
    """
    gray = _to_gray(image, is_rgb=is_rgb)
    h, w = gray.shape

    if h <= 2 or w <= 2:
        return 0.0

    kernel = np.array(
        [[1, -2, 1], [-2, 4, -2], [1, -2, 1]],
        dtype=np.float64,
    )

    filtered = cv2.filter2D(gray, cv2.CV_64F, kernel)
    sigma_sum = float(np.sum(np.abs(filtered[1 : h - 1, 1 : w - 1])))

    normalization = np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2))
    return float(sigma_sum * normalization)


def evaluate_frame_quality(
    image: np.ndarray,
    is_rgb: bool = True,
    use_scharr: bool = False,
    use_fft: bool = False,
) -> Dict[str, Any]:
    """
    Комплексная оценка качества изображения (IQA) на основе всех метрик модуля:
    Лапласиана, Тененграда, уровня шума Иммеркера, пикселизации (Собель/Шарр + (опционально) FFT),
    освещенности и контраста.

    Алгоритм работает в три этапа:
    1. Жесткая отсечка критических дефектов (темнота/пересвет, пустой кадр, сильный расфокус,
       критическая пикселизация).
    2. Нормализация каждой метрики в шкалу [0.0 .. 1.0] с учетом взаимного влияния:
       - адаптивное перераспределение весов резкости (Лапласиан vs Тененград) при слабом контрасте;
       - штраф резкости за высокий цифровой шум и пикселизацию (чтобы шум не имитировал резкость).
    3. Расчет взвешенного интегрального балла в диапазоне [0.0 .. 100.0] и присвоение статуса.

    :param image: входное изображение (numpy.ndarray)
    :param is_rgb: True для формата RGB (по умолчанию в проекте), False для OpenCV BGR
    :param use_scharr: использовать ли фильтр Шарра вместо Собеля в пространственной пикселизации
    :param use_fft: учитывать ли спектральный индекс пикселизации FFT (по умолчанию False, FFT может давать завышенную пикселизацию)
    :return: словарь с полями:
        - 'score' (float): интегральный балл качества [0.0 .. 100.0]
        - 'status' (str): 'EXCELLENT' | 'GOOD' | 'ACCEPTABLE' | 'POOR' | 'REJECT'
        - 'is_acceptable' (bool): пригоден ли кадр для дальнейшего анализа (score >= 40 и нет критических дефектов)
        - 'issues' (List[str]): список выявленных дефектов или предупреждений
        - 'metrics' (Dict[str, float]): сырые значения всех измеренных метрик
        - 'normalized_scores' (Dict[str, float]): нормализованные субоценки [0.0 .. 1.0]
    """
    # Расчет всех первичных метрик
    # Переводим в grayscale один раз для ускорения повторных вычислений
    gray = _to_gray(image, is_rgb=is_rgb)

    laplacian = get_laplacian_blur_score(gray, is_rgb=is_rgb)
    tenengrad = get_tenengrad_blur_score(gray, is_rgb=is_rgb)
    noise = get_noise_level(gray, is_rgb=is_rgb)
    pix_spatial = get_pixelation_score(gray, useScharrCore=use_scharr, is_rgb=is_rgb)
    illumination, contrast = get_illumination_and_contrast(image, is_rgb=is_rgb)
    
    if use_fft:
        pix_fft = get_fft_pixelation_score(gray, is_rgb=is_rgb) if use_fft else 0.0 # FFT дает завышенный уровень пикселизации TODO: выяснить, почему
        # Итоговая пикселизация берется по худшему из двух детекторов (пространственного и частотного)
        effective_pixelation = max(pix_spatial, pix_fft)
    else:
        # Только Собель/Шарр
        effective_pixelation = pix_spatial
    
    metrics: Dict[str, float] = {
        'laplacian': round(laplacian, 2),
        'tenengrad': round(tenengrad, 2),
        'noise': round(noise, 3),
        'pixelation': round(effective_pixelation, 2),
        'illumination': round(illumination, 2),
        'contrast': round(contrast, 2),
    }
    
    issues: List[str] = []
    critical_reject = False
    
    # Этап 1: Проверка критических порогов (жесткая отсечка брака)
    if illumination < 40.0:
        issues.append("Critical underexposure (too dark)")
        critical_reject = True
    elif illumination > 225.0:
        issues.append("Critical overexposure (blown highlights)")
        critical_reject = True
    elif illumination < 80.0:
        issues.append("Low illumination")
    elif illumination > 190.0:
        issues.append("High illumination")
    
    if contrast < 15.0:
        issues.append("Critical low contrast (flat/blank frame)")
        critical_reject = True
    elif contrast < 35.0:
        issues.append("Low contrast")
    
    if laplacian < 30.0 and tenengrad < 150.0:
        issues.append("Critical blur (out of focus)")
        critical_reject = True
    elif laplacian < 50.0 and tenengrad < 300.0:
        issues.append("Moderate blur")
    
    if effective_pixelation > 50.0:
        issues.append("Critical pixelation or heavy compression artifacts")
        critical_reject = True
    elif effective_pixelation > 25.0:
        issues.append("Noticeable pixelation or JPEG artifacts")
    
    if noise > 8.0:
        issues.append("High digital noise")
    elif noise > 3.5:
        issues.append("Moderate digital noise")
    
    # Этап 2: Нормализация метрик в единую шкалу [0.0 .. 1.0]
    
    # Освещенность (трапециевидная функция: оптимум в [80..190], спад до 0 на границах 30 и 240)
    if 80.0 <= illumination <= 190.0:
        s_lum = 1.0
    elif illumination < 80.0:
        s_lum = max(0.0, (illumination - 30.0) / (80.0 - 30.0))
    else:
        s_lum = max(0.0, (240.0 - illumination) / (240.0 - 190.0))
    
    # Контраст (оптимум при contrast >= 55)
    s_con = min(1.0, max(0.0, contrast / 55.0))
    
    # Уровень шума (до sigma=1.5 штраф отсутствует, при sigma >= 10.0 оценка падает в 0)
    s_noise = max(0.0, min(1.0, 1.0 - max(0.0, noise - 1.5) / 8.5))
    
    # Пикселизация (при 0% -> 1.0, при >= 50% -> 0.0)
    s_pix = max(0.0, min(1.0, 1.0 - effective_pixelation / 50.0))
    
    # Резкость (комбинация Лапласиана и Тененграда)
    s_lap = min(1.0, max(0.0, laplacian / 150.0))
    s_ten = min(1.0, max(0.0, tenengrad / 600.0))
    
    # При слабом контрасте (< 35) Лапласиан занижается, поэтому повышаем вес Тененграда
    if contrast < 35.0:
        s_sharp_raw = 0.3 * s_lap + 0.7 * s_ten
    else:
        s_sharp_raw = 0.6 * s_lap + 0.4 * s_ten
    
    # Коррекция резкости на шум и пикселизацию, чтобы высокочастотный шум
    # и ступеньки сжатия не маскировались под полезную детализацию
    s_sharp_clean = s_sharp_raw * (0.5 + 0.5 * s_noise) * (0.5 + 0.5 * s_pix)
    
    normalized_scores: Dict[str, float] = {
        'sharpness': round(s_sharp_clean, 3),
        'noise': round(s_noise, 3),
        'pixelation': round(s_pix, 3),
        'illumination': round(s_lum, 3),
        'contrast': round(s_con, 3),
    }
    
    # Этап 3: Расчет интегрального взвешенного балла [0.0 .. 100.0]
    raw_score = 100.0 * (
        0.35 * s_sharp_clean
        + 0.20 * s_noise
        + 0.20 * s_pix
        + 0.15 * s_lum
        + 0.10 * s_con
    )
    
    # Если сработала жесткая отсечка брака, ограничиваем максимальный балл сверху порогом 39.0
    if critical_reject:
        final_score = round(min(raw_score, 39.0), 2)
        status = 'REJECT'
        is_acceptable = False
    else:
        final_score = round(raw_score, 2)
        if final_score >= 80.0:
            status = 'EXCELLENT'
            is_acceptable = True
        elif final_score >= 60.0:
            status = 'GOOD'
            is_acceptable = True
        elif final_score >= 40.0:
            status = 'ACCEPTABLE'
            is_acceptable = True
        else:
            status = 'POOR'
            is_acceptable = False
    
    return {
        'score': final_score,
        'status': status,
        'is_acceptable': is_acceptable,
        'issues': issues,
        'metrics': metrics,
        'normalized_scores': normalized_scores,
    }
