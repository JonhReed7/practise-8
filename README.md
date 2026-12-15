# Filament Challenge 2026 · трек B

Ищем точки пересечения центральных линий филаментов на кадрах
микроскопии. В каталоге [`artur/`](artur) находится первое решение
для сравнения в команде. Оно работает на CPU. Веса включены в репозиторий.

- [Исследование данных и выбор метода](docs/artur/approach.md)
- [Устройство детектора и правила измерения качества](docs/artur/architecture.md)

## Запуск

Проверено в Windows на Python 3.12.3, PyTorch 2.5.0 CPU и Intel Core
i5-12450H. Команды для PowerShell из корня репозитория с установленным
`uv` и Python 3.12.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r artur/requirements.txt
.venv/Scripts/python.exe -m artur.predict --input data/synthetic/S0052.zip --output outputs
.venv/Scripts/python.exe -m artur.predict --input data/real --output outputs
```

Можно также использовать `python -m venv .venv` и
`.venv/Scripts/python.exe -m pip install -r artur/requirements.txt`.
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

## Воспроизведение

```powershell
python -m pytest -q tests
python -m artur.explore data/synthetic
python -m artur.evaluate data/synthetic --split dev --sweep
python -m artur.evaluate data/synthetic --split dev
python -m artur.evaluate data/synthetic --split val
```

Сеть обучена на 54 записях. Для подбора порога используются 9 отдельных
записей dev. Ещё 9 записей val отложены для независимой проверки.
На dev при пороге 0,65 и допуске 3 пикселя получено 288 верных
срабатываний, 241 ложное срабатывание и 183 пропуска. F1 равен 0,5760.

Повторное обучение необязательно. Для него нужны все 54 обучающих ZIP
и полный `index.csv`. Веса сохраняются отдельно от поставляемой модели.

```powershell
python -m artur.train data/synthetic --output runs/base.safetensors
python -m artur.evaluate data/synthetic --weights runs/base.safetensors --split dev
```

При обучении используется seed 2026, 12 119 фрагментов, 20 эпох, размер
батча 128, AdamW и косинусное снижение шага с 0,003 до 0,00015.
Повороты на кратный 90° угол, отражения и изменение контраста
применяются только при обучении. Побитовое совпадение весов после
повторного обучения на другом оборудовании не гарантируется.
