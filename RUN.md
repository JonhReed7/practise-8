# Воспроизведение трека B

Команды для PowerShell из корня решения. Проверено на Windows, Python
3.12.1, Intel Core i5-9300HF, PyTorch 2.5.0 CPU в четыре потока. GPU не
нужен. Практический ориентир для предсказаний — 4 ГБ свободной памяти.
Одна запись 30 × 512 × 512 занимает порядка 5–10 с при уже загруженной
сети. Загрузка Python и библиотек требует дополнительного времени.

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
Дополнительные модели и обучение для запуска не нужны.

## Данные и предсказание

Скачать [S0052.zip](https://zenodo.org/records/24190760/files/S0052.zip?download=1)
в `data/synthetic/` без распаковки и [реальный TIFF](https://zenodo.org/records/21991618/files/motility_assay_sequence_01.tif?download=1)
в `data/real/`. Для оценки добавить `index.csv` и ZIP нужной выборки из
[набора синтетики](https://doi.org/10.5281/zenodo.24190760). Идентификаторы
приведены в [описании разбиения](docs/approach.md).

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
четырёх поворотов, порог 0,35, подавление дублей до 3 пикселей включительно.
Предсказание детерминировано в одной среде. На другом CPU возможны численные
различия. [Повторное обучение](README.md#воспроизведение) использует только
train. Для `radial` веса не нужны. Для `hybrid` используются те же веса.

## Контрольный этап

После публикации данных поместить их в отдельную папку, например
`data/control`. При совместимом формате запустить зафиксированную версию
`& $python -m src.predict --input data/control --output outputs/control`.
Использовать пустой выходной каталог. Сверить число записей и кадров,
упаковать только предусмотренные техническим приложением результаты.
JSON и CSV пока являются внутренними форматами. Уточнить формат по
приложению до фиксации решения. После дедлайна нельзя подбирать параметры,
изменять веса или исправлять точки вручную.
