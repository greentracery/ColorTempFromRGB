# ImageColorTemp API Reference / Справочник API

---

## English

All core classes and functions can be imported directly from the top-level package `imagecolortemp`:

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

> **Note on color format:** All image quality functions accept a `numpy.ndarray` in 2D grayscale `(H, W)` or 3/4-channel `(H, W, 3)` / `(H, W, 4)` layout. By default, `is_rgb=True` is expected. If you pass frames directly from OpenCV (`cv2.imread`, `cv2.VideoCapture`), set `is_rgb=False` (or `is_bgr=True` in `IMG2Layers` methods).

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
  Estimates additive white Gaussian noise (σ) using John Immerkær's fast convolution algorithm (`< 1.0`: clean, `1.0..3.5`: low noise, `> 8.0`: heavy digital noise).

### 3. Color Layers & Conversions (`IMG2Layers`)

Utility class for splitting color layers, converting between RGB/BGR and CMYK spaces, and computing average color values and brightness.

* **`get_rgb_matrix(image: np.ndarray, is_bgr: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`** *(static)*
  Splits a 3-channel (`RGB`/`BGR`) or 4-channel (`RGBA`/`BGRA`) array into three 2D channel arrays `(R, G, B)`. Alpha channel is ignored. Set `is_bgr=True` for OpenCV BGR arrays.
* **`get_cmyk_matrix(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`** *(static)*
  Splits a 4-channel `CMYK` array of shape `(H, W, 4)` into four 2D channel arrays `(C, M, Y, K)`.
* **`rgb_to_cmyk(image: np.ndarray, is_bgr: bool = False) -> np.ndarray`** *(classmethod)*
  Vectorized conversion of a 3-channel `RGB` (or `BGR` if `is_bgr=True`) array `(H, W, 3)` into a 4-channel `CMYK` array `(H, W, 4)` (`uint8` in `[0..255]`).
* **`cmyk_to_rgb(image: np.ndarray, to_bgr: bool = False) -> np.ndarray`** *(classmethod)*
  Vectorized conversion of a 4-channel `CMYK` array `(H, W, 4)` into a 3-channel `RGB` (or `BGR` if `to_bgr=True`) array `(H, W, 3)` (`uint8` in `[0..255]`).
* **`get_average_colorvalues(color_layers: Sequence[np.ndarray], mode: str = 'mean') -> List[int]`** *(classmethod)*
  Calculates average pixel values (`0..255`) per layer using `'mean'` or `'median'`. Raises `ValueError` for unsupported modes.
* **`get_mean_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]`** *(static)*
  Computes arithmetic mean (`0..255`) for each 2D layer.
* **`get_median_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]`** *(static)*
  Computes median (`0..255`) for each 2D layer.
* **`get_average_brightness(average_layer_values: Sequence[Union[int, float]], color_space: str = 'RGB') -> int`** *(static)*
  Calculates overall brightness in `[0..100]` using HSV Value (`max(R, G, B)`) for `'RGB'`/`'RGBA'` or ink density inversion for `'CMYK'`.
* **`img_from_array(img: np.ndarray) -> Image.Image`** *(static)*
  Converts a NumPy array into a `PIL.Image.Image` object.
* **`img_to_array(img_filename: str, keep_alpha: bool = False) -> np.ndarray`** *(static, deprecated)*
  Loads an image file directly into a NumPy array without lossy JPEG re-encoding.

### 4. Video Stream Capture (`VideoCapture`)

Wrapper around `cv2.VideoCapture` for reading frames from USB cameras, video files, or RTSP streams in RGB format.

* **`VideoCapture(video_source: Union[int, str] = 0)`**
  Opens the video source (`0` for default webcam, file path, or RTSP URL) and reads frame dimensions (`width`, `height`).
* **`grab() -> bool`**
  Grabs the next frame from the video source without decoding (useful for skipping frames between intervals).
* **`retrieve() -> Tuple[bool, Optional[np.ndarray]]`**
  Decodes and returns the grabbed frame converted to `RGB` color space.
* **`get_frame() -> Tuple[bool, Optional[np.ndarray]]`**
  Reads and returns `(status, frame_rgb)` in a single call.
* **`release() -> None`**
  Releases the underlying OpenCV capture device.

---

## Русский

Все основные классы и функции доступны для прямого импорта из корневого пакета `imagecolortemp`:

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

> **Примечание о формате цвета:** Все функции оценки качества принимают массив `numpy.ndarray` в формате 2D grayscale `(H, W)` либо 3/4-канальном `(H, W, 3)` / `(H, W, 4)`. По умолчанию ожидается порядок каналов `RGB(A)` (`is_rgb=True`). При передаче кадров напрямую из OpenCV (`cv2.imread`, `cv2.VideoCapture`) укажите `is_rgb=False` (либо `is_bgr=True` в методах `IMG2Layers`).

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
  Оценивает уровень аддитивного белого гауссова шума (σ) по алгоритму Иммеркера (`< 1.0`: чистое изображение, `1.0..3.5`: естественный шум, `> 8.0`: сильный цифровой шум).

### 3. Цветовые слои и конвертация (`IMG2Layers`)

Вспомогательный класс для разделения изображения на цветовые слои, конвертации между пространствами RGB/BGR и CMYK, а также расчёта средних значений цвета и яркости.

* **`get_rgb_matrix(image: np.ndarray, is_bgr: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`** *(статический)*
  Разделяет 3-канальный (`RGB`/`BGR`) или 4-канальный (`RGBA`/`BGRA`) массив на три отдельных 2D-слоя `(R, G, B)`. Альфа-канал игнорируется. Для OpenCV-массивов укажите `is_bgr=True`.
* **`get_cmyk_matrix(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`** *(статический)*
  Разделяет 4-канальный массив `CMYK` формы `(H, W, 4)` на четыре отдельных 2D-слоя `(C, M, Y, K)`.
* **`rgb_to_cmyk(image: np.ndarray, is_bgr: bool = False) -> np.ndarray`** *(метод класса)*
  Векторизованная конвертация 3-канального изображения `RGB` (или `BGR` при `is_bgr=True`) формы `(H, W, 3)` в 4-канальный массив `CMYK` формы `(H, W, 4)` (`uint8` в диапазоне `[0..255]`).
* **`cmyk_to_rgb(image: np.ndarray, to_bgr: bool = False) -> np.ndarray`** *(метод класса)*
  Векторизованная конвертация 4-канального массива `CMYK` формы `(H, W, 4)` в 3-канальное изображение `RGB` (или `BGR` при `to_bgr=True`) формы `(H, W, 3)` (`uint8` в диапазоне `[0..255]`).
* **`get_average_colorvalues(color_layers: Sequence[np.ndarray], mode: str = 'mean') -> List[int]`** *(метод класса)*
  Вычисляет среднее значение пикселей (`0..255`) по каждому слою в режиме `'mean'` (среднее) или `'median'` (медиана). При передаче неизвестного режима выбрасывает `ValueError`.
* **`get_mean_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]`** *(статический)*
  Вычисляет среднее арифметическое (`0..255`) для каждого 2D-слоя.
* **`get_median_colorvalues(color_layers: Sequence[np.ndarray]) -> List[int]`** *(статический)*
  Вычисляет медиану (`0..255`) для каждого 2D-слоя.
* **`get_average_brightness(average_layer_values: Sequence[Union[int, float]], color_space: str = 'RGB') -> int`** *(статический)*
  Возвращает общую яркость кадра в диапазоне `[0..100]` по каналу Value модели HSV (`max(R, G, B)`) для `'RGB'`/`'RGBA'` или по инверсии плотности красок для `'CMYK'`.
* **`img_from_array(img: np.ndarray) -> Image.Image`** *(статический)*
  Конвертирует массив NumPy в объект `PIL.Image.Image`.
* **`img_to_array(img_filename: str, keep_alpha: bool = False) -> np.ndarray`** *(статический, устаревший)*
  Загружает файл изображения напрямую в массив NumPy без повторного сжатия с потерями.

### 4. Захват видеопотока (`VideoCapture`)

Обёртка над `cv2.VideoCapture` для чтения кадров с веб-камер, видеофайлов или RTSP-потоков с автоматическим приведением в формат RGB.

* **`VideoCapture(video_source: Union[int, str] = 0)`**
  Открывает видеоисточник (`0` — камера по умолчанию, путь к файлу или RTSP-ссылка) и определяет размеры кадра (`width`, `height`).
* **`grab() -> bool`**
  Захватывает следующий кадр из потока без декодирования (удобно для пропуска кадров в паузах между замерами).
* **`retrieve() -> Tuple[bool, Optional[np.ndarray]]`**
  Декодирует захваченный кадр и возвращает его в цветовом пространстве `RGB`.
* **`get_frame() -> Tuple[bool, Optional[np.ndarray]]`**
  Считывает и возвращает кортеж `(status, frame_rgb)` за один вызов.
* **`release() -> None`**
  Освобождает устройство захвата видео.
