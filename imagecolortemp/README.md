# ImageColorTemp - Calculate average color temperature for RGB(A) image.

## API Reference (English)

All functions and classes below can be imported directly from the top-level package `imagecolortemp`:

```python
from imagecolortemp import (
    ColorTempModel,
    IMG2Layers,
    VideoCapture,
    evaluate_frame_quality,
    get_laplacian_blur_score,
    get_tenengrad_blur_score,
    get_pixelation_score,
    get_fft_pixelation_score,
    get_illumination_and_contrast,
    get_noise_level,
)
```

> **Note on color format:** All image quality functions accept a `numpy.ndarray` in 2D grayscale `(H, W)` or 3/4-channel `(H, W, 3)` / `(H, W, 4)` layout. By default, `is_rgb=True` is expected. If you pass frames directly from OpenCV (`cv2.imread`, `cv2.VideoCapture`), set `is_rgb=False`.

---

### 1. Color Temperature Model (`ColorTempModel`)

Blackbody radiation data model (based on Mitchell Charity's dataset) for mapping RGB values to Correlated Color Temperature (CCT) in Kelvin.

* **`ColorTempModel(data_path: Optional[str] = None)`**  
  Initializes the model and loads the blackbody lookup table (`bbr_color.txt` by default).
* **`get_color_temp_from_rgb(r: int, g: int, b: int, cmf: str = '10deg') -> Tuple[int, float]`**  
  Returns `(temperature_k, similarity)` for 8-bit RGB values (`0..255`).
  * `cmf`: Color Matching Function (`'10deg'` for CIE 1964 or `'2deg'` for CIE 1931 with Judd-Vos corrections).
  * `similarity`: normalized proximity to the Planckian locus in `[0.0 .. 1.0]` (`1.0` = exact match).
* **`get_color_temp_from_rgbn(rn: float, gn: float, bn: float, cmf: str = '10deg') -> Tuple[int, float]`**  
  Same as above, but accepts pre-normalized RGB values in `[0.0 .. 1.0]`.
* **`get_color_temp_batch(rgb_array: np.ndarray, cmf: str = '10deg', is_normalized: bool = False) -> np.ndarray`**  
  Vectorized batch calculation for an array of shape `(N, 3)` or an entire image `(H, W, 3)`. Returns an array of temperatures `(K)` matching `rgb_array.shape[:-1]`.
* **`rgb_normalize(r: float, g: float, b: float) -> Tuple[float, float, float]`** *(static)*  
  Normalizes RGB values into `[0.0 .. 1.0]` relative to the brightest channel.
* **`rgb_from_normal(rn: float, gn: float, bn: float) -> Tuple[int, int, int]`** *(static)*  
  Converts normalized `[0.0 .. 1.0]` RGB values back to 8-bit integers `[0 .. 255]`.

---

### 2. Image Quality Assessment (`frame_quality`)

* **`evaluate_frame_quality(image: np.ndarray, is_rgb: bool = True, use_scharr: bool = False, use_fft: bool = False) -> Dict[str, Any]`**  
  Performs comprehensive Image Quality Assessment (IQA) with hard rejection thresholds for severe defects and cross-metric adjustments (penalizing sharpness for high noise/pixelation).
  * **Returns a dictionary:**
    * `'score'` (`float`): composite weighted score in `[0.0 .. 100.0]` (capped at `39.0` on critical defects).
    * `'status'` (`str`): `'EXCELLENT'` (`>=80`), `'GOOD'` (`60..79.9`), `'ACCEPTABLE'` (`40..59.9`), `'POOR'` (`<40`), or `'REJECT'` (critical defect).
    * `'is_acceptable'` (`bool`): `True` if `score >= 40.0` and no critical defects were found.
    * `'issues'` (`List[str]`): list of detected quality warnings or critical defects.
    * `'metrics'` (`Dict[str, float]`): raw values (`'laplacian'`, `'tenengrad'`, `'noise'`, `'pixelation'`, `'illumination'`, `'contrast'`).
    * `'normalized_scores'` (`Dict[str, float]`): normalized sub-scores in `[0.0 .. 1.0]` (`'sharpness'`, `'noise'`, `'pixelation'`, `'illumination'`, `'contrast'`).
* **`get_laplacian_blur_score(image: np.ndarray, is_rgb: bool = True) -> float`**  
  Computes sharpness via the variance of the Laplacian operator (`> 100`: sharp, `50..100`: moderate, `< 50`: blurry).
* **`get_tenengrad_blur_score(image: np.ndarray, is_rgb: bool = True) -> float`**  
  Computes sharpness using mean squared Sobel gradients (`> 300`: sharp, `< 150`: out of focus). More reliable than Laplacian on low-contrast scenes.
* **`get_pixelation_score(image: np.ndarray, useScharrCore: bool = False, is_rgb: bool = True) -> float`**  
  Estimates spatial pixelation / blockiness (`0.0 .. 100.0%`) by measuring the concentration of strictly orthogonal (`0°` / `90°`) edges using Sobel or Scharr filters.
* **`get_fft_pixelation_score(image: np.ndarray, threshold_sigma: float = 4.0, is_rgb: bool = True) -> float`**  
  Estimates periodic grid/block artifacts (`0.0 .. 100.0%`) via 2D Fast Fourier Transform with a Hann window and spectral background subtraction.
* **`get_illumination_and_contrast(image: np.ndarray, is_rgb: bool = True) -> Tuple[float, float]`**  
  Converts the frame to `YCrCb` and returns `(illumination, contrast)` from the luminance (`Y`) channel (`illumination` norm: `80..190`; `contrast` norm: `> 35`).
* **`get_noise_level(image: np.ndarray, is_rgb: bool = True) -> float`**  
  Estimates additive white Gaussian noise ($\sigma$) using John Immerkær's fast convolution algorithm (`< 1.0`: clean, `1.0..3.5`: low noise, `> 8.0`: heavy digital noise).

---

### 3. Image Layers & Brightness (`IMG2Layers`)

Helper class for extracting color channels (`RGB` / `CMYK`), loading/converting NumPy arrays, and computing average channel values and perceptual brightness.

* **`img_to_array(img_filename: str, keep_alpha: bool = False) -> np.ndarray`** *(static)*  
  Loads an image file directly into a `numpy.ndarray` (`RGB`, `RGBA`, or grayscale `L`) without lossy re-encoding.
* **`img_from_array(img: np.ndarray) -> PIL.Image.Image`** *(static)*  
  Converts a `numpy.ndarray` back to a Pillow `Image` object.
* **`get_rgb_matrix(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`**  
  Splits an `RGB(A)` image array into three 2D channel arrays `(R, G, B)`. Raises `ValueError` for grayscale images.
* **`get_cmyk_matrix(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`**  
  Converts an image array to `CMYK` and returns four 2D channel arrays `(C, M, Y, K)`.
* **`get_average_colorvalues(color_layers: Sequence[np.ndarray], mode: str = 'mean') -> List[int]`**  
  Calculates the average (`'mean'` or `'median'`) pixel value (`0..255`) for each channel layer.
* **`get_mean_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]`** *(static)*  
  Returns mean values (`0..255`) across all pixels for each layer.
* **`get_median_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]`** *(static)*  
  Returns median values (`0..255`) across all pixels for each layer.
* **`get_average_brightness(average_layer_values: Sequence[Union[int, float]], color_space: str = 'RGB') -> int`** *(static)*  
  Calculates overall image brightness in `[0..100]` (`HSV` Value channel for `RGB`/`RGBA`, or ink-equivalent brightness for `CMYK`).

---

### 4. Video & Stream Capture (`VideoCapture`)

Wrapper around OpenCV `cv2.VideoCapture` for unified frame grabbing from webcams, video files, image sequences, and RTSP streams with automatic `BGR -> RGB` conversion.

* **`VideoCapture(video_source: Union[int, str] = 0)`**  
  Opens the specified camera index, file path, or stream URL and initializes frame dimensions (`width`, `height`) and overlay font settings.
* **`grab() -> bool`**  
  Grabs the next frame from the video source without decoding (useful for skipping frames in real-time RTSP streams).
* **`retrieve() -> Tuple[bool, Optional[np.ndarray]]`**  
  Decodes and returns `(status, frame_rgb)` for a previously grabbed frame.
* **`get_frame() -> Tuple[bool, Optional[np.ndarray]]`**  
  Reads, decodes, and returns `(status, frame_rgb)` in a single step.
* **`release() -> None`**  
  Releases the underlying OpenCV capture resource.

---
---

## Справочник API (Русский)

Все функции и классы доступны для прямого импорта из корневого пакета `imagecolortemp`:

```python
from imagecolortemp import (
    ColorTempModel,
    IMG2Layers,
    VideoCapture,
    evaluate_frame_quality,
    get_laplacian_blur_score,
    get_tenengrad_blur_score,
    get_pixelation_score,
    get_fft_pixelation_score,
    get_illumination_and_contrast,
    get_noise_level,
)
```

> **Примечание о формате цвета:** Все функции оценки качества принимают массив `numpy.ndarray` в формате 2D grayscale `(H, W)` либо 3/4-канальном `(H, W, 3)` / `(H, W, 4)`. По умолчанию ожидается порядок каналов `RGB(A)` (`is_rgb=True`). При передаче кадров напрямую из OpenCV (`cv2.imread`, `cv2.VideoCapture`) укажите `is_rgb=False`.

---

### 1. Модель цветовой температуры (`ColorTempModel`)

Модель излучения чёрного тела (на основе данных Mitchell Charity) для перевода значений RGB в коррелированную цветовую температуру (Кельвины).

* **`ColorTempModel(data_path: Optional[str] = None)`**  
  Инициализирует модель и загружает таблицу излучения чёрного тела (по умолчанию `bbr_color.txt`).
* **`get_color_temp_from_rgb(r: int, g: int, b: int, cmf: str = '10deg') -> Tuple[int, float]`**  
  Возвращает кортеж `(temperature_k, similarity)` для 8-битных значений RGB (`0..255`).
  * `cmf`: функция сложения цветов (`'10deg'` — CIE 1964 или `'2deg'` — CIE 1931 с поправками Джадда–Воса).
  * `similarity`: степень близости цвета к кривой излучения чёрного тела в диапазоне `[0.0 .. 1.0]` (`1.0` — точное совпадение).
* **`get_color_temp_from_rgbn(rn: float, gn: float, bn: float, cmf: str = '10deg') -> Tuple[int, float]`**  
  Аналогично предыдущему методу, но принимает предварительно нормализованные значения RGB в диапазоне `[0.0 .. 1.0]`.
* **`get_color_temp_batch(rgb_array: np.ndarray, cmf: str = '10deg', is_normalized: bool = False) -> np.ndarray`**  
  Векторизованный пакетный расчёт цветовой температуры для массива пикселей формы `(N, 3)` или целого кадра `(H, W, 3)`. Возвращает массив температур `(K)` формы `rgb_array.shape[:-1]`.
* **`rgb_normalize(r: float, g: float, b: float) -> Tuple[float, float, float]`** *(статический)*  
  Нормализует значения RGB в диапазон `[0.0 .. 1.0]` относительно максимального канала.
* **`rgb_from_normal(rn: float, gn: float, bn: float) -> Tuple[int, int, int]`** *(статический)*  
  Переводит нормализованные значения `[0.0 .. 1.0]` обратно в 8-битный диапазон `[0 .. 255]`.

---

### 2. Оценка качества изображения (`frame_quality`)

* **`evaluate_frame_quality(image: np.ndarray, is_rgb: bool = True, use_scharr: bool = False, use_fft: bool = False) -> Dict[str, Any]`**  
  Выполняет комплексную оценку качества изображения (IQA) с жёсткой отсечкой критического брака и взаимной коррекцией метрик (штраф резкости за высокий шум и пикселизацию).
  * **Возвращает словарь:**
    * `'score'` (`float`): интегральный взвешенный балл в диапазоне `[0.0 .. 100.0]` (при критических дефектах ограничивается сверху значением `39.0`).
    * `'status'` (`str`): категория качества — `'EXCELLENT'` (`>=80`), `'GOOD'` (`60..79.9`), `'ACCEPTABLE'` (`40..59.9`), `'POOR'` (`<40`) или `'REJECT'` (обнаружен критический дефект).
    * `'is_acceptable'` (`bool`): `True`, если `score >= 40.0` и отсутствуют критические дефекты.
    * `'issues'` (`List[str]`): список выявленных дефектов и предупреждений.
    * `'metrics'` (`Dict[str, float]`): сырые значения метрик (`'laplacian'`, `'tenengrad'`, `'noise'`, `'pixelation'`, `'illumination'`, `'contrast'`).
    * `'normalized_scores'` (`Dict[str, float]`): нормализованные субоценки в шкале `[0.0 .. 1.0]` (`'sharpness'`, `'noise'`, `'pixelation'`, `'illumination'`, `'contrast'`).
* **`get_laplacian_blur_score(image: np.ndarray, is_rgb: bool = True) -> float`**  
  Оценивает резкость через дисперсию оператора Лапласа (`> 100`: чёткий кадр, `50..100`: средняя резкость, `< 50`: размытие/расфокус).
* **`get_tenengrad_blur_score(image: np.ndarray, is_rgb: bool = True) -> float`**  
  Оценивает резкость методом Тененграда по среднему квадратов градиентов Собеля (`> 300`: чёткий кадр, `< 150`: сильный расфокус). Устойчивее Лапласиана на малоконтрастных сценах.
* **`get_pixelation_score(image: np.ndarray, useScharrCore: bool = False, is_rgb: bool = True) -> float`**  
  Вычисляет уровень пространственной пикселизации и блочности (`0.0 .. 100.0%`) по концентрации строго ортогональных (`0°` и `90°`) границ с помощью фильтров Собеля или Шарра.
* **`get_fft_pixelation_score(image: np.ndarray, threshold_sigma: float = 4.0, is_rgb: bool = True) -> float`**  
  Оценивает выраженность регулярной блочной сетки (`0.0 .. 100.0%`) с помощью 2D-преобразования Фурье (с окном Ханна и вычитанием локального фона спектра).
* **`get_illumination_and_contrast(image: np.ndarray, is_rgb: bool = True) -> Tuple[float, float]`**  
  Переводит кадр в пространство `YCrCb` и возвращает `(illumination, contrast)` по яркостному каналу `Y` (норма освещённости: `80..190`; норма контраста: `> 35`).
* **`get_noise_level(image: np.ndarray, is_rgb: bool = True) -> float`**  
  Оценивает уровень аддитивного белого гауссова шума ($\sigma$) по алгоритму Иммеркера (`< 1.0`: чистое изображение, `1.0..3.5`: естественный шум, `> 8.0`: сильный цифровой шум).

---

### 3. Цветовые слои и яркость (`IMG2Layers`)

Вспомогательный класс для извлечения цветовых каналов (`RGB` / `CMYK`), загрузки изображений в массивы NumPy и расчёта средних значений каналов и яркости.

* **`img_to_array(img_filename: str, keep_alpha: bool = False) -> np.ndarray`** *(статический)*  
  Загружает файл изображения напрямую в массив `numpy.ndarray` (`RGB`, `RGBA` или grayscale `L`) без повторного сжатия с потерями.
* **`img_from_array(img: np.ndarray) -> PIL.Image.Image`** *(статический)*  
  Преобразует массив `numpy.ndarray` обратно в объект `PIL.Image.Image`.
* **`get_rgb_matrix(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`**  
  Разделяет массив `RGB(A)`-изображения на три двумерных массива каналов `(R, G, B)`. Вызывает `ValueError` для чёрно-белых (`grayscale`) изображений.
* **`get_cmyk_matrix(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`**  
  Конвертирует массив изображения в пространство `CMYK` и возвращает четыре двумерных массива каналов `(C, M, Y, K)`.
* **`get_average_colorvalues(color_layers: Sequence[np.ndarray], mode: str = 'mean') -> List[int]`**  
  Вычисляет среднее (`'mean'`) или медианное (`'median'`) значение яркости пикселей (`0..255`) для каждого цветового слоя.
* **`get_mean_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]`** *(статический)*  
  Возвращает среднее арифметическое значение (`0..255`) по всем пикселям для каждого слоя.
* **`get_median_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]`** *(статический)*  
  Возвращает медианное значение (`0..255`) по всем пикселям для каждого слоя.
* **`get_average_brightness(average_layer_values: Sequence[Union[int, float]], color_space: str = 'RGB') -> int`** *(статический)*  
  Вычисляет общую яркость изображения в диапазоне `[0..100]` (по каналу Value модели `HSV` для `RGB`/`RGBA` или по эквиваленту плотности красок для `CMYK`).

---

### 4. Захват видео и потоков (`VideoCapture`)

Обёртка над `cv2.VideoCapture` для унифицированного получения кадров с веб-камер, видеофайлов, последовательностей изображений и RTSP-потоков с автоматической конвертацией цвета `BGR -> RGB`.

* **`VideoCapture(video_source: Union[int, str] = 0)`**  
  Открывает указанный индекс камеры, путь к файлу или URL потока, определяет разрешение кадра (`width`, `height`) и параметры шрифта для аннотаций.
* **`grab() -> bool`**  
  Захватывает следующий кадр из источника без декодирования (удобно для пропуска лишних кадров в RTSP-потоке в реальном времени).
* **`retrieve() -> Tuple[bool, Optional[np.ndarray]]`**  
  Декодирует и возвращает кортеж `(status, frame_rgb)` для ранее захваченного кадра.
* **`get_frame() -> Tuple[bool, Optional[np.ndarray]]`**  
  Считывает, декодирует и возвращает `(status, frame_rgb)` за один вызов.
* **`release() -> None`**  
  Освобождает ресурсы захвата видео OpenCV.
