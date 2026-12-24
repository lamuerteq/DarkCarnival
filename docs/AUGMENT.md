# Синтетическая аугментация: `tools/augment.py`

Добавляет в игровые кадры/видео синтетические препятствия и окклюдеры, чтобы проверять
распознавание на более сложных и уникальных условиях. Использует только `cv2` и `numpy`.

## Быстрый старт

```powershell
# 3 препятствия + движущиеся окклюдеры на слотах 0, 5, 12 на отрезке 2–10 с
.venv\Scripts\python.exe tools\augment.py --input in.mp4 --output out.mp4 `
    --obstacles 3 --occlude-slots "0,5,12" --occluder-mode moving --from 2 --to 10 --seed 7

# Перекрыть 25% слотов полупрозрачными блобами + шум и яркость
.venv\Scripts\python.exe tools\augment.py --input in.mp4 --output out_hard.mp4 `
    --occlude-slots 0.25 --opacity 0.6 --noise 6 --brightness -15 --seed 1

# Обрезать видео до 5–20 с, добавить препятствия и лёгкий зум, FPS 30
.venv\Scripts\python.exe tools\augment.py --input in.mp4 --output clip.mp4 `
    --start 5 --end 20 --fps 30 --obstacles 2 --scale 1.1 --seed 3
```

В конце выводится число записанных кадров и фактический путь результата. Если `mp4v`
не открылся, автоматически используется `XVID` с расширением `.avi` (путь будет указан в выводе).

## Параметры CLI

| Параметр | Описание |
|---|---|
| `--input`, `--output` | Входное и выходное видео (обязательные). |
| `--obstacles N` | Число синтетических препятствий: цветные/серые эллипсы, прямоугольники, многоугольники. |
| `--occlude-slots SPEC` | Слоты сетки для окклюдеров: индексы `"0,5,12"`, диапазон `"2-5"` или доля `"0.25"` (случайные 25% слотов, детерминированно по `--seed`). |
| `--occlude-fraction F` | Дополнительно перекрыть долю слотов `0..1`. |
| `--occluder-mode static\|moving` | Статичный блоб на слоте или движущийся (колебания вокруг слота). По умолчанию `static`. |
| `--opacity 0..1` | Непрозрачность окклюдеров (по умолчанию `0.92`; `1.0` — полностью непрозрачный). |
| `--from`, `--to` | Окно действия эффектов в секундах (по умолчанию с начала и до конца). |
| `--noise S` | Сигма гауссова шума (единицы 0..255; `0` — выкл). |
| `--brightness B` | Аддитивная добавка к яркости (например `-20` или `25`). |
| `--scale K` | Цифровой зум с сохранением размера кадра (`>1` — центр. кроп, `<1` — поля средним цветом). |
| `--fps F` | FPS выходного видео (`0` — как в исходном, иначе `30`). |
| `--start`, `--end` | Отрезок входного видео в секундах (`--end` не включается). |
| `--seed N` | Зерно генератора; одинаковый seed + время дают одинаковый результат. |

Важно: `--from/--to` ограничивают **окно действия эффектов** (препятствия, окклюдеры, шум,
яркость), а `--start/--end` обрезают **входное видео**.

## Python API

```python
import cv2
from tools.augment import AugmentParams, augment_frame, augment_video

cap = cv2.VideoCapture("in.mp4")
ok, frame = cap.read()
cap.release()

params = AugmentParams(
    obstacles=3,
    occlude_slots=[0, 5, 12],
    occluder_mode="moving",
    occluder_opacity=0.9,
    noise=4.0,
    brightness=10.0,
    scale=1.0,
    seed=7,
    from_s=0.0,
    to_s=None,
)
out = augment_frame(frame, t=1.25, grid=None, params=params)  # форма и dtype сохраняются

# Или всё видео целиком:
res = augment_video("in.mp4", "out.mp4", params, start=0.0, end=15.0, fps=30.0)
print(res["frames"], res["output"])
```

- `augment_frame(frame, t, grid=None, params=None, rng=None)` не изменяет исходный массив,
  возвращает новый кадр той же формы и `dtype` (значения обрезаются в `0..255`).
  Поддерживаются `HxW`, `HxWx1`, `HxWx3` (BGR) и `HxWx4` (BGRA).
- `grid` — объект с атрибутом `.slots` (например `Grid` проекта), массив координат `(N, 2)`
  или `None`. При `grid=None` используется простая сетка 8×3 (24 слота) в центральной части кадра.
- Окклюдеры рисуются только в пределах окна `from_s..to_s`; `rng` при `None` заменяется
  детерминированными генераторами от `params.seed` и времени `t`.

## Тесты

```powershell
.venv\Scripts\python.exe -m unittest tests.test_augment -v
```

Тесты быстрые, используют синтетические кадры 320×180 и не требуют реальных видео.
