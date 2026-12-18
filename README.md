# ImageColorTemp - Calculate average color temperature for RGB(A) image.

This module determines the average color temperature of an image by applying the black-body radiation model 
developed by Mitchell Charity (http://www.vendian.org/mncharity/dir3/blackbody/UnstableURLs/bbr_color.html), 
which relates R, G, and B values ​​to color temperature.

The module also enables the assessment of image (frame) quality, including a blur index 
(calculated via the variance of the Laplacian operator and/or the Tenengrad method), 
the level of pixelation (using Sobel or Scharr filters), illumination (average brightness) and contrast, 
and the level of digital noise (based on the Immerkaer algorithm).
Comprehensive image quality assessment (IQA) based on the aforementioned criteria, resulting in an integrated weighted score `[0.0 .. 100.0]`

Модуль для определения средней цветовой температуры изображения с использованием модели излучения черного тела, 
разработанной Mitchell Charity (http://www.vendian.org/mncharity/dir3/blackbody/UnstableURLs/bbr_color.html), 
связывающей значения R, G, B с цветовой температурой. 
Так же модуль позволяет произвести оценку качества изображения (кадра) - индекс размытия (с помощью дисперсии оператора Лапласа 
и/или на основе метода Тененграда), уровень пикселизации (используя фильтры Собеля или Шарра), 
освещенность (среднюю яркость) и контраст кадра, уровень цифрового шума (по алгоритму Иммеркера).
Комплексная оценка качества изображения (IQA) по вышеперечисленным критериям с получением интегрального взвешенного балла `[0.0 .. 100.0]`

Homepage: https://github.com/greentracery/ImageColorTemp

## Requirements:
    
    - Python >= 3.6

    - Pillow
    
    - Numpy
    
    - OpenCV

## Build:

```python3 setup.py sdist``` (or ```python3 -m build --sdist```).

## Usage:
    
```shell
    [python3] main.py [-url="rtsp://url_of_stream_source"] [-file="file_source"] [-ci=0] [-p=10] [-q=90] [-m=median|mean] [-log="logfile"]
```

or

```shell
    [python3] -m imagecolortemp.app [-url="rtsp://url_of_stream_source"] [-file="file_source"] [-ci=0] [-p=10] [-q=90] [-m=median|mean] [-log="logfile"]
```

## Tests:

```python3 -m unittest discover -s tests -v```


## Install & Uninstall:

```shell 
    pip install dist/imagecolortemp-0.1.0.tar.gz 

    pip uninstall imagecolortemp
```

## Import libraries:

```python

    from imagecolortemp import ColorTempModel, IMG2Layers
    
    from imagecolortemp import evaluate_frame_quality
    
    from imagecolortemp import get_laplacian_blur_score, get_tenengrad_blur_score, get_pixelation_score, get_fft_pixelation_score, get_illumination_and_contrast, get_noise_level

```

Screenshots:

- Normal lightning, ~5000 К:

![Normal lightning, ~5000 К](img/normal_lightning.jpg)

- UV-lamp, ~ 8000-40000 K (camera w/o UV-filter):

![UV-lamp, ~ 8000-40000 K (camera w/o UV-filter)](img/uv_lightning.jpg)

- Red lamp , ~ 3700 K:

![Red lamp, ~ 3700 K](img/red_lamp.jpg)


