# Демо-записи и автоматическая оценка трекера

## Зачем это нужно

Одна запись не доказывает надёжность: трекер может отлично работать на
1440x810 с русским UI и ломаться на английском, 1920x1080, 30 fps, раннем
старте без отсчёта или при перекрытии героями. Поэтому изменения трекера
проверяются набором коротких демо-клипов командой `python tools/eval.py`.
Набор растёт от реальных ошибок: трекер где-то ошибся — добавь клип в
`demos/` и GT к нему, чтобы ошибка не вернулась незамеченной.

## Где хранить

- **Видео:** `demos/`, `demos/videos/` или `dataset/videos/`. В git видео не
  попадает: `*.mp4`/`*.mkv` уже в корневом `.gitignore`, а `demos/.gitignore`
  игнорирует всё содержимое `demos/`, кроме служебных файлов (`manifest.example.json`,
  `.gitignore`, `.gitkeep`).
- **Манифест:** `dataset/manifest.json` (приоритетнее) или `demos/manifest.json`.
  Образец: `demos/manifest.example.json` — скопируй в `demos/manifest.json`
  и поправь пути/убери отсутствующие клипы.
- **Ground truth (GT):** JSON в формате `tools/ground_truth.json` и
  `tools/ground_truth_2.json`. Если положить GT рядом с видео как `<clip>.json`
  (или `<clip>.gt.json`, или `ground_truth/<clip>.json`), eval подхватит его
  сам. Если имя видео совпадает с полем `"video"` в `tools/ground_truth*.json`,
  GT тоже подхватится автоматически (для клипов, не перечисленных в манифесте).
- **`DC_DATASET`** (папка или путь к `manifest.json`) заменяет манифест и
  папки по умолчанию.

Без манифеста eval обходит `demos/`, `demos/videos/`, `dataset/videos/`,
`dataset/` (или только `--videos DIR` и `DIR/videos`) и ищет sidecar-JSON у
каждого видео. Sidecar — это либо GT, либо блок ожиданий:
`{"expected": {"start": false, "lock": false}, "notes": "..."}`.

## Формат manifest.json

Пути — относительно папки манифеста (запасной вариант — относительно корня
репозитория); можно абсолютные.

```json
{
  "videos": [
    {
      "id": "ru-pan-ref2",
      "video": "videos/2026-12-22 15-54-25.mp4",
      "ground_truth": "../tools/ground_truth_2.json",
      "expected": {
        "start": true, "lock": true, "unlock": true,
        "start_window": [6.0, 6.6],
        "lock_window": [6.0, 6.6],
        "unlock_window": [24.7, 25.6]
      },
      "camera": "pan+fixed", "split": "dev", "notes": "камера едет на reveal"
    },
    {
      "id": "en-full-01", "video": "videos/en_full_01.mp4",
      "ground_truth": "videos/en_full_01.json", "split": "dev"
    },
    {
      "id": "neg-desktop", "video": "videos/neg_desktop.mp4",
      "negative": true, "notes": "рабочий стол — старта быть не должно"
    }
  ]
}
```

Поддерживается и просто список записей, и ключи `cases`/`entries`/`clips`.
Поля записи:

- `video` — путь к записи (обязательно). Можно имя файла — eval поищет его
  в `--videos` папке и папках по умолчанию.
- `ground_truth` (или `gt`) — путь к GT; необязательно.
- `id` — имя для таблицы/JSON (по умолчанию имя файла без расширения).
- `negative: true` — эквивалент `expected: {start:false, lock:false, unlock:false, finish:false}`.
- `expected` — ожидания триггера:
  - `start`, `lock`, `unlock`, `finish`: `true` — событие должно быть,
    `false` — события быть не должно;
  - `start_window`, `lock_window`, `unlock_window`, `finish_window`:
    `[min_s, max_s]` — хотя бы одно событие должно попасть в окно (включительно);
  - `start_ref_s` — свой ориентир для `start_latency_s`, если в GT нет `timeline`;
  - `trigger.false_start` в результате = `true`, если `start`/`lock` ожидались
    `false`, а старт/блокировка произошли.
- `camera`, `notes`, `split`, `tags` — необязательные метаданные, попадают в JSON.

## Формат ground truth

Полный GT — как в `tools/ground_truth.json`. Обязательны `reveal.loot`,
`bursts`, `final.loot`; остальное можно опустить:

```json
{
  "video": "clip.mp4",
  "fps": 60,
  "reveal": { "time_s": [4.3, 9.7], "loot": ["B", "B", "S", "... всего 24"] },
  "bursts": [
    { "n": 1, "time_s": [11.05, 12.45],
      "pairs": [[1, 2], [3, 4], "... 10 непересекающихся пар"],
      "static": [0, 18, 20, 23] }
  ],
  "final": { "loot": ["B", "S", "S", "... всего 24"], "big_500": [0, 5], "heart": 10 },
  "timeline": {
    "title_only_first_visible": { "time_s": 6.03 },
    "nachali_first_visible": { "time_s": 26.57 }
  }
}
```

- Слоты 0..23 — построчно, 4 ряда x 6 столбцов, 0 — левый верхний.
- Коды: `B` — большой мешок (500), `S` — малый мешок (150), `T` — том (+3),
  `H` — сердце (жизнь команды). Обычный состав: 12 B, 7 S, 4 T, 1 H.
- `bursts` — 7 волн (или сколько реально в игре); в каждой 10 непересекающихся
  пар соседних слотов и 4 статичных слота. `time_s` — окно движения волны
  (падение и сборка ящиков — не волна).
- `final.loot` — карта после всех волн; `big_500` и `heart` необязательны,
  но помогают самопроверке.
- `timeline` необязателен: `title_only_first_visible` (или `title_first_visible`,
  `pregame_countdown_last_visible`) задаёт ориентир для `start_latency_s`;
  конец последней волны (`bursts[-1].time_s[1]`) — для `unlock_latency_s`.
  Если у ключа есть только `frame`, используется `fps`.
- В GT можно добавить `"expected": {...}` — eval учтёт его (значения из
  манифеста важнее). Для негатива GT не нужен: достаточно `expected`/`negative`.

## Какие записи сделать (первые 10–15 клипов)

| # | Файл | Что проверяет | GT / ожидание |
|---|------|---------------|---------------|
| 1 | `ru_camera_pan.mp4` | русский UI, камера едет на reveal, полная игра (эталон 2) | GT, `start/lock/unlock` |
| 2 | `ru_fixed_new_arena.mp4` | фиксированная камера, другой раунд/арена/скин героя | GT |
| 3 | `en_full_01.mp4` | английский UI: `MYSTERY SHUFFLE`, `SIDESHOW N`, `Escape!`, полная игра | GT |
| 4 | `en_full_02.mp4` | английский UI, другие герои/окклюзия/ракурс | GT |
| 5 | `early_start.mp4` | ранний старт: игроки нажали раньше, цифр отсчёта почти нет (<0.2 с), старт по `TITLE` | GT |
| 6 | `occlusion_heroes.mp4` | герои, полоски здоровья, питомец перекрывают лут и ящики; ответ читается по чистым окнам | GT |
| 7 | `occlusion_banner_chat.mp4` | баннер `ЗАПОМИНАЙТЕ`/`MEMORIZE` или чат поверх поля во время reveal | GT |
| 8 | `hud_1920x1080_80.mp4` | 1920x1080, HUD scale 80% | GT |
| 9 | `hud_1920x1080_100.mp4` | 1920x1080, HUD scale 100% | GT |
| 10 | `hud_1920x1080_120.mp4` | 1920x1080, HUD scale 120% | GT |
| 11 | `res_1280x720.mp4` | 1280x720, 60 fps | GT |
| 12 | `res_2560x1440.mp4` | 2560x1440 (масштаб и производительность) | GT |
| 13 | `fps30_or_alt_tab.mp4` | запись 30 fps или alt-tab/потеря фокуса во время shuffle | GT; проверить также `--step 2` |
| 14 | `neg_other_minigame.mp4` | другая мини-игра или обычный матч | `negative: true`, старта/лока нет |
| 15 | `neg_desktop_or_postgame.mp4` | рабочий стол, меню или хвост после игры (`0:00` → `Спасайтесь!`/`Escape!`) | `expected: {start:false, lock:false}` |
| 16 | `neg_late_join.mp4` | запись началась в середине shuffle/opening (поздний запуск) | `expected: {start:false, lock:false}` |

Требования к записи:

- 40–70 секунд: начало до появления панели/отсчёта, затем reveal, 7 волн,
  открытие ящиков и 1–2 секунды после исчезновения поля.
- Одна игра на клип, без склеек и пропусков; оригинал в 60 fps (низкий FPS
  проверяется отдельным клипом 30 fps или `--step`).
- Только клиентская область Dota 2 в borderless-окне, 16:9 (1440x810,
  1280x720, 1920x1080, 2560x1440), без рамок окна, панели задач и оверлеев
  (Discord, стрим-виджеты) поверх HUD: левый верхний угол с панелью, таймер
  сверху по центру и поле ящиков должны быть видны.
- У позитивных клипов с GT все 24 слота reveal должны быть хотя бы раз видны
  без героев/баннера, а итог — подтверждаться открытием ящиков.
- Негативы: в записи не должно быть начала мини-игры; `expected` обязателен.

## Как размечать

1. Скопируй клип в `demos/videos/` и прогони анализатор:
   `python -m darkcarnival.analyzer "demos/videos/clip.mp4" --out out/clip`.
   В консоли будет ход игры (слоты 500 и сердце из reveal в строке «новая
   игра…», пары волн «волна N: … пар […]»), итоговая карта и «Лучшие».
   Это **черновик**, а не истина — дальше только ручная сверка.
2. **Reveal:** 24 метки `reveal.loot` (B/S/T/H). Смотри кадры из `reveal.time_s`
   (шаг 0.25–0.5 с), спорные слоты — крупным планом на нескольких кадрах.
   Сверь количества (обычно 12/7/4/1).
3. **Bursts:** ровно 7 волн, в каждой 10 непересекающихся пар и 4 `static`.
   Проверяй по 3–4 кадрам на волну (начало, середина, конец). Не считай волной
   падение/сборку ящиков и поворот крышек. Пары одинаковых классов (B↔B и т.п.)
   визуально неотличимы — важен итог, а не конкретная пара.
4. **Final:** итоговая карта. Можно получить, прогнав reveal через проверенные
   пары, но обязательно сверь с реальным открытием: модель/вспышка лута при
   открытии ящика + строка чата (`+500`, `+150`, «том», «жизнь» / `500`, `150`,
   `tome`, `life`) + счёт/табло. Заполни `final.big_500` и `final.heart`.
5. **Самопроверка:** `final.loot` — перестановка `reveal.loot` (те же количества);
   пары в волне не пересекаются; слоты в диапазоне 0..23.
6. **Timeline** (по желанию): `title_only_first_visible`, `nachali_first_visible`
   с `time_s` или `frame` — по ним считаются задержки старта/разблокировки.
7. **Негативы:** GT не нужен; опиши `expected` в манифесте или sidecar
   `<clip>.json` (например, `{"expected": {"start": false, "lock": false}}`).

## Как запускать

```powershell
# всё по умолчанию: dataset/manifest.json или demos/manifest.json + demos/ и dataset/videos/
python tools/eval.py

# явные пути
python tools/eval.py --manifest demos/manifest.json --out out/eval
python tools/eval.py --videos demos --out out/eval

# только первый клип; каждый 2-й кадр; строгий режим
python tools/eval.py --quick
python tools/eval.py --videos demos --step 2
python tools/eval.py --strict

# другой набор через переменную окружения
$env:DC_DATASET = "D:\datasets\dc_demos"; python tools/eval.py
```

Eval пишет `eval_summary.json` в `--out` (по умолчанию `out/eval/`). Если видео
не найдено — пишет пустую сводку и выходит с кодом `0`. Коды возврата: `0` —
FAIL нет (или видео нет), `1` — есть FAIL, `2` — ошибка манифеста/аргументов.
Ошибка отдельного клипа (нет видео/GT, битый JSON, исключение анализатора) —
это `FAIL` в таблице, а не падение eval.

## Как читать результаты

Колонки таблицы:

- `STATUS` — `PASS` / `FAIL` / `INFO`;
- `REVEAL`, `FINAL` — совпадение меток с GT (`24/24` — идеально);
- `BURSTS` — разобрано волн / волн в GT (`7/7`);
- `PAIRS` — `совпало/всего+лишние` пары по всем волнам (`70/70+0` — идеально);
- `PICKS` — сколько из топ-3 подсказок трекера попали в `B`/`H` по GT;
- `FLAG` — число слотов с низкой уверенностью (`?`);
- `WRONG!` — число ошибок в итоговой карте, которые трекер НЕ пометил `?`
  (главная метрика честности, должно быть `0`);
- `START`, `LOCK`, `UNLOCK` — первые времена старта, блокировки и разблокировки мыши;
- `TIME`, `FPS` — время прогона и эффективный fps (шаг `--step` — в заголовке
  и в JSON `runtime.step`).

Правила статуса:

- **GT-клип:** `PASS`, если `reveal 24/24`, `final 24/24`, число волн совпадает,
  `wrong_unflagged = 0` и выполнены все `expected` (если заданы). Ошибки в слотах,
  честно помеченных `?` (`wrong_flagged`), не валят клип, но видны в `FLAG` и
  деталях. С `--strict` дополнительно требуется точное совпадение пар
  (`70/70`, extra=0, missed=0).
- **Негатив** (`expected.start=false` или `expected.lock=false`, либо `negative:true`):
  `PASS`, если нет старта/блокировки и других запрещённых `expected` событий;
  иначе `FAIL` и `trigger.false_start = true`.
- **Без GT и без expected** — `INFO`: под таблицей строка со стадией, числом игр,
  волнами, `reveal_conf`, числом `?`, подсказками и итоговой картой
  (`B` — мешок 500, `H` — сердце, `o` — малый мешок или том, `?` — неизвестно).
- Ошибка конфигурации/файла — `FAIL` с причиной `ERROR ...`.

В `eval_summary.json`: `cases` (по клипу: `status`, `reasons`, `runtime`
(`wall_s`, `frames`, `fps`, `step`), `trigger` (`starts`, `locks`, `unlocks`,
`finishes`, `aborts`, `false_start`, `start_latency_s`, `unlock_latency_s`,
`lock_to_unlock_s`), `log` (сводка без GT), `gt` (`reveal_ok`, `final_ok`,
`n_bursts`, `bursts` с `extra`/`missed`, `pairs` (`matched`, `total`, `extra`,
`missed`, `precision`, `recall`), `flagged`, `wrong_flagged`, `wrong_unflagged`),
`picks`) и `summary` (счётчики `passed/failed/info` и средние по GT и временам).
`start_latency_s` = первый старт минус момент `TITLE` из `timeline` GT (или
`expected.start_ref_s`); `unlock_latency_s` = последняя разблокировка минус
конец последней волны GT.

## Dev / holdout

Первые клипы (примерно 60%) — `dev` (`"split": "dev"`): на них можно смотреть
ошибки и править трекер. Остальные (40%) — `holdout` (`"split": "holdout"`):
прогоняй их редко (перед релизом или крупным изменением) и не подгоняй под них
константы, иначе они перестанут быть независимой проверкой. Новые записи
добавляй в holdout, а особенно ценные переноси в dev.
