# DepthCrafter via Replicate

Минимальная обвязка для запуска `chenxwh/depthcrafter` через Replicate без локальной тяжелой GPU-инференции.

Проект рассчитан на один ролик за запуск и хранит секреты в `.env`.

## Что важно сразу

- Вход для Replicate лучше готовить как `mp4` с constant frame rate.
- Для покадрового совпадения выхода со входом нужно, чтобы рабочий входной клип уже укладывался в лимиты модели.
- На `2026-04-05` у версии `chenxwh/depthcrafter:1c9bfc62fd0750ddadeccf1af4cdef4d74a8a064debd8152ade87f3c9dc30d2b` в Replicate:
  - `process_length`: от 1 до 280 кадров
  - `target_fps`: целое число
  - `window_size`: по умолчанию 110
  - `overlap`: по умолчанию 15
  - `max_res`: по умолчанию 1024
  - выход: `depth_video`, опционально `npz`

## Что нужно с вашей стороны

- Аккаунт Replicate с активным биллингом и API token.
- На пустом аккаунте запуск может вернуть `402 Insufficient credit`; для этого проекта биллинг нужно пополнить заранее.
- Файл `.env` в корне проекта:

```env
REPLICATE_API_TOKEN=r8_xxx
```

- Подготовленный входной ролик.

## Требования к входному ролику

Рекомендуемый рабочий формат для API:

- контейнер: `mp4`
- кодек: `H.264`
- pixel format: `yuv420p`
- fps: integer CFR, например `24`
- без аудио
- размер файла для локальной загрузки: до `100 MB` по документации Replicate; если больше, лучше передавать HTTPS URL

## Ограничения, которые влияют на ваш кейс

Ваш пример: `13 секунд * 24 fps = 312 кадров`.

Это больше лимита `process_length=280`, поэтому в текущем виде такой клип нельзя прогнать как один проход и одновременно сохранить `1:1` соответствие каждому исходному кадру.

Практически есть два безопасных варианта:

1. Подготовить рабочий клип длиной не больше `280` кадров.
   Для `24 fps` это максимум `11.6667` секунды.
2. Подготовить рабочий клип с меньшим integer fps.
   Например, `13 секунд * 15 fps = 195 кадров`, что уже проходит.

Если нужна именно глубина для всех `312` кадров оригинального 24fps-клипа, следующий шаг после этого MVP будет chunking/stitching нескольких проходов. В текущей версии репозитория этого пока нет.

## Совпадение результата со входом

Сама модель может внутренне менять рабочее разрешение:

- если размер больше `max_res`, ролик уменьшается
- размер обычно приводится к кратности `64`

Из-за этого сырой `depth_video` от Replicate не обязан один в один совпасть по разрешению с исходником.

Скрипт в этом репозитории поэтому делает две стадии:

1. отправляет ролик в Replicate
2. если в системе есть `ffmpeg/ffprobe`, приводит скачанный `depth_video` к тем же:
   - width / height
   - fps
   - frame count

Итоговый файл сохраняется как `*_depth_conformed.mp4`.

## Быстрый старт

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Заполните `.env`, затем:

```powershell
python .\run_depthcrafter.py --input .\input\shot.mp4 --target-fps 24 --process-length 280 --output-dir .\output
```

Если нужен `npz`:

```powershell
python .\run_depthcrafter.py --input .\input\shot.mp4 --target-fps 24 --process-length 280 --save-npz
```

## Подготовка секвенции из Nuke

Так как API модели принимает видео, из секвенции лучше сначала собрать рабочий ролик.

Пример через `ffmpeg`:

```powershell
ffmpeg -framerate 24 -start_number 1001 -i .\plates\shot.%04d.png -an -c:v libx264 -pix_fmt yuv420p -crf 12 -preset slow .\input\shot_24fps.mp4
```

Для `exr` логика та же, только другой шаблон входа.

## Основные аргументы скрипта

- `--input`: локальный путь к видео или HTTPS URL
- `--output-dir`: куда сохранять результаты
- `--target-fps`: fps результата на стороне модели; для совпадения ставьте fps входного клипа
- `--process-length`: число кадров для обработки, максимум `280`
- `--max-res`: максимальная сторона, по умолчанию `1024`
- `--num-denoising-steps`: число denoising steps
- `--guidance-scale`: scale для guidance
- `--window-size`: размер окна
- `--overlap`: overlap окна
- `--save-npz`: сохранять `npz`
- `--save-exr`: сохранять `npz` и сразу конвертировать глубину в `EXR`-секвенцию с `Z` channel
- `--no-conform-output`: не приводить скачанный depth-видео к параметрам исходника

## Что делает скрипт

- читает `REPLICATE_API_TOKEN` из `.env`
- по возможности проверяет входной ролик через `ffprobe`
- предупреждает, если ролик не укладывается в ограничения модели
- запускает `chenxwh/depthcrafter` на Replicate
- скачивает `depth_video` и опционально `npz`
- при `--save-exr` раскладывает `npz` в последовательность `frame_0000.exr`, `frame_0001.exr`, ... с float-каналом `Z`
- если доступны `ffmpeg/ffprobe`, создает conformed depth-видео под параметры входника

## Источники

Проверено `2026-04-05`.

- Replicate model page: https://replicate.com/chenxwh/depthcrafter
- Replicate API schema for current version: https://replicate.com/chenxwh/depthcrafter/versions/1c9bfc62fd0750ddadeccf1af4cdef4d74a8a064debd8152ade87f3c9dc30d2b/api
- Replicate Python quickstart: https://replicate.com/docs/get-started/python/
- Replicate input files docs: https://replicate.com/docs/topics/predictions/input-files
- Tencent DepthCrafter repository: https://github.com/Tencent/DepthCrafter
