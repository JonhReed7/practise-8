# Filament Challenge 2026 · трек B

Детектор находит пересечения центральных линий филаментов на кадрах
микроскопии. Свёрточная сеть строит карту отклика по трём соседним кадрам.
Для каждого кадра детектор возвращает координаты пересечений и оценку
уверенности. Для запуска достаточно CPU, веса входят в репозиторий.

На 270 кадрах отложенных синтетических записей детектор нашёл 560 из
801 пересечения. При допуске 3 пикселя **F1 = 0,7157**, медианная ошибка
совпавших точек составила 0,593 пикселя. Это локальная проверка на открытых
данных. Результат контрольного тестирования пока неизвестен.

- [Исследование данных и выбор метода](docs/approach.md)
- [Устройство детектора и правила измерения качества](docs/architecture.md)
- [Сравнение версий, проверка и ограничения](docs/results.md)
- [Радиальный метод и эксперименты с гибридом](docs/radial.md)
- [Исследовательский отчёт](report.md) и [инструкция запуска](RUN.md)
- [Итоги ревью](docs/review.md) и [подготовка к защите](docs/defense.md)

## Структура проекта

| Каталог | Назначение |
| --- | --- |
| [`src/`](src/) | Чтение данных, подготовка эталонов, запуск и оценка детекторов |
| [`src/heatmap/`](src/heatmap/) | Свёрточная сеть, её обучение и поиск точек на карте отклика |
| [`src/radial.py`](src/radial.py) | Независимый поиск по яркости и направлениям нитей без весов |
| [`src/detectors.py`](src/detectors.py) | Выбор метода и объединение геометрии с откликом сети |
| [`examples/`](examples/) | Предсказания сети и размеченные примеры кадров |
| [`weights/`](weights/) | Обученные веса |
| [`tests/`](tests/) | Тесты обработки данных, детектора и метрик |
| [`docs/`](docs/) | Методика и результаты экспериментов |

## Запуск

Проверено в Windows на Python 3.12.3, PyTorch 2.5.0 CPU и Intel Core
i5-12450H. Команды для PowerShell из корня репозитория с установленным
`uv` и Python 3.12.

```powershell
uv venv --python 3.12 .venv
uv pip install --link-mode=copy --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m src.predict --input data/synthetic/S0052.zip --output outputs
.venv/Scripts/python.exe -m src.predict --input data/real --output outputs
```

Можно также использовать `python -m venv .venv` и
`.venv/Scripts/python.exe -m pip install -r requirements.txt`.
В командах ниже `python` обозначает интерпретатор этого окружения.

- [Синтетические данные](https://doi.org/10.5281/zenodo.24190760).
  Положите `index.csv` и архивы `S0001.zip` … `S0072.zip` в
  `data/synthetic/`. Для одного предсказания достаточно одного архива.
- [Реальная запись](https://doi.org/10.5281/zenodo.21991618).
  Для второго примера положите файл `motility_assay_sequence_01.tif` в
  `data/real/`. Можно указать путь к любому отдельному полутоновому TIFF.

При передаче папки обрабатываются TIFF и ZIP в ней, а также
`*/stack.tif` в подпапках. Файлы `centerline.tif` и `mask.tif` пропускаются.
Если одна запись лежит в виде архива и распакованной папки, укажите
путь к одной из копий.

В `outputs/<имя записи>.json` сохраняются все кадры с нуля, в том числе
кадры без точек. Координаты в пикселях исходного изображения. Начало
в центре верхнего левого пикселя, x растёт вправо, y вниз. Пример структуры
с условными значениями приведён ниже.

```json
{
  "sequence_id": "example",
  "frames": [
    {"frame": 0, "points": [{"x": 40.2, "y": 17.8, "score": 0.81}]},
    {"frame": 1, "points": []}
  ]
}
```

Формат выхода и радиус сопоставления рабочие. Для контрольной сдачи
их нужно сверить с техническим приложением организаторов.

## Выбор детектора и экспорт

По умолчанию работает `heatmap`. Для сравнения укажите `radial` или
`hybrid`. Разделяйте каталоги результатов разных методов. Опция `--csv`
добавляет таблицу к JSON. У пустого кадра заполнены только `sequence_id`
и `frame`. В именах входных записей регистр не различается при поиске
совпадений, чтобы избежать перезаписи файлов в Windows.

```powershell
python -m src.predict --input data/synthetic/S0052.zip --output outputs/radial --detector radial --csv
python -m src.predict --input data/real --output outputs/hybrid --detector hybrid --csv
python -m src.illustrate data/synthetic/S0052.zip outputs/radial/S0052.json outputs/radial/frame6.png --frame 6 --truth
```

Для `radial` параметры `--weights` и `--single-pass` неприменимы.
Разметку читает только команда построения рисунка с `--truth` и модули
обучения и оценки. Команда предсказания использует только исходные кадры.

## Воспроизведение

```powershell
python -m pytest -q tests
python -m src.explore data/synthetic
python -m src.evaluate data/synthetic --split dev --sweep
python -m src.evaluate data/synthetic --split dev
python -m src.evaluate data/synthetic --split val
```

Сеть обучена на 54 записях. Для выбора версии и порога 0,35 использованы
9 отдельных записей dev. Ещё 9 записей val отложены для независимой
проверки. Эталонные точки вычисляются из `tracks.csv` во время оценки.
Для предсказаний разметка не нужна.

Повторное обучение необязательно. Для него нужны все 54 обучающих ZIP
и полный `index.csv`. Веса сохраняются отдельно от поставляемой модели.

```powershell
python -m src.heatmap.train data/synthetic --output runs/base.safetensors
python -m src.heatmap.train data/synthetic --refine runs/base.safetensors --temporal --output runs/temporal.safetensors
python -m src.evaluate data/synthetic --weights runs/temporal.safetensors --split dev
```

На обоих этапах используются seed 2026, 20 эпох, размер батча 128, AdamW
и косинусное снижение шага до 0,00015. Первый этап начинается с шага
0,003 на 12 119 фрагментах. Второй начинается с 0,0015 на 19 038 фрагментах
и добавляет соседние кадры. Побитовое совпадение весов после повторного
обучения на другом оборудовании не гарантируется.

Повторный запуск второго этапа в чистом окружении на той же машине
дал побитово одинаковые веса. Размер `weights/heatmap.safetensors` равен
62 140 байтам, SHA-256 равна
`4f2c5ef0d409f8439f76c2a0919710cface4e079e6af1bc7e3caaeca16087218`.
