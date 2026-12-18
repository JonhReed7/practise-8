# Воспроизведение трека B

Команды для PowerShell из корня решения. Проверено на Windows, Python
3.12.1, Intel Core i5-9300HF, PyTorch 2.5.0 CPU в четыре потока. GPU не
нужен. Практический ориентир для предсказаний — 4 ГБ свободной памяти.
Одна запись 30 × 512 × 512 занимает порядка 5–10 с при уже загруженной
сети. Загрузка Python и библиотек требует дополнительного времени.

Для воспроизведения итогового варианта используйте `heatmap-verified` с
порогом 0,40. Без явного выбора детектора программа запускает базовую
сеть `heatmap` с порогом 0,35.

## Установка

```powershell
uv venv --python 3.12 .venv
uv pip install --link-mode=copy --python .venv/Scripts/python.exe -r requirements.txt
$python = ".venv/Scripts/python.exe"
& $python -m pytest -q -p no:cacheprovider tests
```

Без uv можно создать окружение через `py -3.12 -m venv .venv` и выполнить
`.venv/Scripts/python.exe -m pip install -r requirements.txt`.
Использовать Python этого окружения во всех командах.

Веса сети находятся в `weights/heatmap.safetensors` (62 140 байт).
SHA-256 `4f2c5ef0d409f8439f76c2a0919710cface4e079e6af1bc7e3caaeca16087218`.
Для `heatmap-verified` также нужен `weights/verifier.safetensors` (54 908 байт).
SHA-256 `986d360e6e1af6335011b3a82957cba2e660a7a7c3ab6ef2d52011e789b16b16`.
Оба файла входят в комплект. Обучение для запуска не требуется.

## Данные и предсказание

Скачать [S0052.zip](https://zenodo.org/records/24190760/files/S0052.zip?download=1)
в `data/synthetic/` без распаковки и [реальный TIFF](https://zenodo.org/records/21991618/files/motility_assay_sequence_01.tif?download=1)
в `data/real/`. Для оценки добавить `index.csv` и ZIP нужной выборки из
[набора синтетики](https://doi.org/10.5281/zenodo.24190760). Идентификаторы
приведены в [описании разбиения](docs/approach.md).

### Итоговый вариант

```powershell
& $python -m src.predict --input data/synthetic/S0052.zip --output outputs/synth --detector heatmap-verified --threshold 0.40
& $python -m src.check_predictions --input data/synthetic/S0052.zip --output outputs/synth
& $python -m src.predict --input data/real --output outputs/real --detector heatmap-verified --threshold 0.40
& $python -m src.check_predictions --input data/real --output outputs/real
```

При одной записи в каждом каталоге ожидается по 30 кадров, 91 точка
на S0052 и 32 на реальной записи. [Примеры JSON](examples/verified/).
Для повторения оценки на полных выборках при допуске 3 пикселя ожидаются
F1 0,7416 на dev и 0,7245 на val.

```powershell
& $python -m src.evaluate data/synthetic --detector heatmap-verified --split dev --min-f1 0.74 --json runs/dev.json
& $python -m src.evaluate data/synthetic --detector heatmap-verified --split val --json runs/val.json
```

### Базовый вариант и иллюстрации

```powershell
& $python -m src.predict --input data/synthetic/S0052.zip --output outputs --csv
& $python -m src.predict --input data/real --output outputs --csv
& $python -m src.illustrate data/synthetic/S0052.zip outputs/S0052.json outputs/S0052-06.png --frame 6 --truth
& $python -m src.illustrate data/real/motility_assay_sequence_01.tif outputs/motility_assay_sequence_01.json outputs/real-22.png --frame 22
```

В этих двух записях по 30 кадров. Стандартная конфигурация `heatmap`
возвращает 109 и 39 точек соответственно. Сравнить с [examples](examples/).
При передаче папки на вход подать только нужные записи TIFF/ZIP, без
дубликатов. Допускаются подпапки с `stack.tif`. Не смешивать входную
папку и результаты.

Для каждой записи создаётся `<имя>.json` со списком frames, индексом
frame от нуля и массивом points. У точки есть x вправо, y вниз от центра
левого верхнего пикселя и оценка score. Пустой кадр имеет points = [].
Флаг `--csv` дополнительно сохраняет одноимённую таблицу. Выходные файлы
с теми же именами заменяются при повторном запуске.

## Сравнение

```powershell
foreach ($method in "radial","heatmap","hybrid") {
    & $python -m src.evaluate data/synthetic --detector $method --split dev --sweep
    & $python -m src.evaluate data/synthetic --detector $method --split val
}
& $python -m src.benchmark
```

Для проверки отдельных файлов укажите, например,
`--split val --sequences S0016 S0018`. Программа помечает такую строку
`val*` и перечисляет записи. При обычном запуске все ZIP выбранной
выборки обязательны. Повтор ID или смешение выборок вызовет ошибку.

Разбиение фиксируется seed 2026. Сеть работает в режиме eval с усреднением
четырёх поворотов, подавление дублей до 3 пикселей включительно.
В итоговом варианте дополнительные повороты карты считаются около пиков,
затем классификатор проверяет кандидатов по пяти кадрам.
Предсказание детерминировано в одной среде. На другом CPU возможны численные
различия. [Повторное обучение](README.md#воспроизведение) использует только
train. Для `radial` веса не нужны. Для `hybrid` используются те же веса.

## Контрольный этап

Сверить форматы с техническим приложением организаторов до фиксации
решения. После выдачи изображений распаковать сданный архив в чистую
папку и установить зависимости. Для совместимого ввода поместить только
нужные TIFF или ZIP в `data/control`. Сверить список записей с выдачей.

```powershell
if (Test-Path outputs/control) { throw "Выберите новый каталог для результатов" }
& $python -m src.predict --input data/control --output outputs/control --detector heatmap-verified --threshold 0.40
if ($LASTEXITCODE -ne 0) { throw "Обработка не завершена" }
& $python -m src.check_predictions --input data/control --output outputs/control
if ($LASTEXITCODE -ne 0) { throw "Проверка результатов не пройдена" }
```

Проверка читает исходные кадры без разметки и сверяет состав каталога
JSON, идентификаторы, число и порядок кадров, координаты и оценки.
Пустые кадры обязательны. Для этой проверки не добавлять `--csv`.
Она не измеряет качество и не подтверждает соответствие внешнему формату.
В отдельный архив результатов включить только файлы, требуемые приложением.
После дедлайна нельзя подбирать параметры, менять веса или править точки.
