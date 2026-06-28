# МАВЕРИК

Локальное приложение для навигации по профилю рельефа: загрузка GeoTIFF/DEM, загрузка высот радиовысотомера, корреляция профиля, расчет траектории и визуализация результата.

## Универсальный запуск

На macOS / Linux:

```bash
python3 install.py
python3 run.py
```

На Windows:

```bat
python install.py
python run.py
```

Если на Windows установлен Python Launcher, также можно:

```bat
py -3 install.py
py -3 run.py
```

## Запуск через готовые скрипты

macOS / Linux:

```bash
chmod +x install.sh run_maverik.sh
./install.sh
./run_maverik.sh
```

Если обычный `python3` на macOS собран без Tkinter, используйте готовый скрипт установки ниже: он сам выберет Python с поддержкой графического окна.

Windows:

Установите Python 3.11+ с сайта python.org и включите галочку `Add Python to PATH`.

Затем в папке проекта запустите:

```bat
install_windows.bat
run_maverik.bat
```

На Windows официальный Python обычно уже содержит Tkinter, поэтому отдельная установка Tkinter не нужна.

## Быстрый запуск после установки

macOS / Linux:

```bash
python3 run.py
```

Windows:

```bat
python run.py
```

Или используйте `run_maverik.sh` / `run_maverik.bat`.

## Проверочный набор

1. Нажмите `Загрузить DEM` и выберите участок карты в формате GeoTIFF.
2. Введите скорость, абсолютную высоту и частоту радиовысотомера.
3. Нажмите `Загрузить высоты` и выберите текстовый файл, где каждая строка содержит одну высоту рельефа в метрах.
4. Нажмите `Запустить анализ`.

Результаты можно сохранить кнопкой `Экспорт`. Файлы будут появляться в папке `output`.
