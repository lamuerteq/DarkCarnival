# Dark Carnival — трекер «Игры в ящики»

Windows · `DarkCarnival.exe` или Python 3.10+ · русский и английский интерфейс

Запоминает **сердце и большие мешки по 500**, следит за ними во время
перемешивания и показывает **топ-3 выбора** в отдельном окне-сетке 4×6 и/или
прозрачными метками прямо поверх ящиков в Dota 2 (ESP-оверлей). По умолчанию
включены оба режима. Окно можно перетащить; его положение сохраняется.
Не перекрывай окно Dota консолью или другими окнами: захват идёт только с окна игры.

![Окно-сетка Dark Carnival](docs/screenshot_grid.png)

## Что программа делает с игрой

**Только пиксели экрана:** без чтения памяти, инжекта, автокликов, отправки
клавиш и другой автоматизации ввода. Программа лишь **блокирует собственную
мышь пользователя на показе лута и перемешивании**: движения, кнопки и колесо.
Клавиатура остаётся доступной.

- **Захват только из Dota 2.** Трекер ждёт окно Dota 2 и захватывает только его
  клиентскую область, без полноэкранного запасного варианта. Кадры анализируются,
  только пока Dota 2 — активное окно на переднем плане (проверяется корневое окно);
  работает в безрамочном и оконном режиме.
- **Статус Dota 2 в консоли и шапке меню** определяется по `game_presence`:
  **«найдено WxH»** — есть пригодное окно; **«найдена (свёрнута)»** — окно игры
  свёрнуто; **«запущена (окно ещё не на экране)»** — `dota2.exe` запущен, но
  окно ещё не готово; **«не найдено (запусти игру)»** — игры нет. Пока игра
  запускается или свёрнута, ожидание на старте печатает соответствующие
  сообщения, а не только «не найдено». Захват и анализ по-прежнему требуют
  развёрнутое окно Dota 2 на переднем плане.
- **Alt+Tab / свёрнутая Dota.** Если окно Dota потеряло фокус, свёрнуто или закрыто,
  анализ пропускается/приостанавливается, мышь освобождается, а схема прячется;
  пиксели других окон в трекер не попадают. При возврате в Dota наблюдение
  продолжается; если шла мини-игра, сессия остаётся на паузе до нажатия F8.
- **F8 — немедленно освободить мышь и поставить трекер на паузу.** Повторное
  F8 продолжает наблюдение (в том числе после возврата из Alt+Tab) без повторной
  блокировки в этой игре.
- Блокировка начинается со старта мини-игры (подтверждённая смена таймера) и длится максимум **30 секунд**. Независимый watchdog освобождает мышь,
  если поток трекера перестал отвечать более 2 секунд.
- После 7-й волны — автоматическая пауза и разблокировка: выбирай сам по сетке.
- Esc / закрытие сетки / Ctrl+C освобождают мышь и завершают работу трекера
  (при запуске из меню — возврат в меню).

Защиты не гарантируются при принудительном завершении или приостановке всего
процесса и на защищённом рабочем столе Windows. Низкоуровневый mouse hook и
фиксация курсора могут не подавить raw input в конкретной версии Dota.
Проверь это в безопасной ситуации; если камера движется — жми F8.
Совместимость с правилами игры и античитом не гарантируется.

## Установка и запуск

### Готовый `DarkCarnival.exe` (рекомендуется)

`DarkCarnival.exe` из Releases — самодостаточная однофайловая сборка PyInstaller:
внутри уже есть Python, OpenCV, Tk и bettercam. **Python устанавливать не нужно**,
установщик не требуется: скачай exe и запусти одним кликом (храни в доступной
для записи папке, не в Program Files). Папка настроек
`%APPDATA%\DarkCarnival` создаётся автоматически при первом запуске. Для
ESP-оверлея и захвата по-прежнему нужен безрамочный или оконный режим Dota 2;
окно игры — на переднем плане.

### Запуск из исходников

1. Скачай исходный **DarkCarnival.zip** из Releases или выбери **Code → Download ZIP**.
   Распакуй весь архив в постоянную папку. Альтернатива: `git clone <URL репозитория>`.
2. Дважды нажми **`install.bat`**. Нужен интернет. Если Python 3.10+ не найден,
   установщик предложит Python 3.13 через `winget`: ответь **Y** или **N**.
   Если winget нет, скачай Python с <https://www.python.org/downloads/>:
   нужна **галочка Add to PATH**, компонент **Tcl/Tk and IDLE**, 64-разрядная версия.
3. Установщик создаст локальную `.venv`, установит библиотеки и ярлык
   **Dark Carnival** на рабочем столе. По желанию создаст **Dark Carnival (фон)**.

Повторный запуск `install.bat` обновляет зависимости и восстанавливает ярлыки.
Не запускай установку поверх работающего трекера. При повреждении окружения
закрой трекер, удали только `.venv` и повтори установку.
Папку после установки лучше не перемещать; если переместил — запусти установщик
снова, чтобы исправить пути ярлыков. Не запускай bat прямо из окна архива.

Ярлык **Dark Carnival** / `DarkCarnival.bat` открывает меню. Без `.venv` он сначала
запустит установщик; при неудаче попробует системный Python, где библиотеки
должны быть установлены отдельно. **DarkCarnival_fon.bat** сразу запускает
фоновое ожидание со свёрнутой консолью. Имя файла намеренно латиницей.
Вручную: `python -m darkcarnival.main` — меню,
`python -m darkcarnival.main live [--background]` — трекер (этот вызов используют bat-файлы).

Сборка exe через GitHub Actions не проверена до первого запуска workflow;
неподписанный exe может вызвать предупреждение SmartScreen.

## Как пользоваться: фоновое ожидание

В Dota включи **«Оконный без рамки»** или оконный режим. Запусти фоновый ярлык
**один раз до мини-игры** и оставь программу работать:

1. Трекер ждёт окно **Dota 2** (если игра ещё не запущена — печатает сообщение
   и ждёт; весь экран не сканирует) и захватывает только клиентскую область
   окна. Пока Dota 2 не на переднем плане или свёрнута, анализ не идёт, мышь
   свободна, схема скрыта.
2. В ожидании ищет слева панель **«ИГРА В ЯЩИКИ»** (русский интерфейс) или
   **«MYSTERY SHUFFLE»** (английский); сетка скрыта. Проверяется весь текст
   заголовка (бинарная маска текста + слово «ЯЩИКИ» / оба слова «MYSTERY» и
   «SHUFFLE»), а не только лента. Шаблоны заголовка учитывают небольшой масштаб
   HUD (0.90–1.10).
3. Старт — только когда **в одном и том же кадре** панель «ИГРА В ЯЩИКИ» /
   «MYSTERY SHUFFLE» видна **и** верхний таймер сменился с обратного отсчёта
   (цифры, «САЙДШОУ N» / «SIDESHOW N» + `0:20`) на одну надпись
   **«САЙДШОУ N» / «SIDESHOW N»**. Запасного старта по показу лута нет: рабочий
   стол, табло после игры, другие мини-игры («ЗА КУЛИСАМИ», «ЗАДАНИЯ» /
   «OBJECTIVES») и прочие случайные экраны не запускают трекер и не
   блокируют мышь.
4. В момент старта начинается сессия с показа лута; мышь блокируется, если
   блокировка включена.
5. Трекер отслеживает **7 волн**, затем ставит наблюдение на паузу и освобождает мышь.
   После 7 волн карта фиксируется: содержимое ящиков больше не меняется
   (перемешивание закончено), отслеживается только то, какие ящики открыты или
   исчезли. Появление баннера «НАЧАЛИ» (в английском интерфейсе — `BEGIN`)
   подтверждает начало выбора и служит резервной разблокировкой.
6. Смотри топ-3 на сетке и выбирай ящики сам. Открытые ящики вычёркиваются;
   низкая уверенность отмечается, а не выдаётся за точный ответ.
7. Когда сверху появляется «САЙДШОУ N» + **«Спасайтесь!»** (в английском
   интерфейсе — «SIDESHOW N» + **«Escape!»**), сессия завершается,
   сетка скрывается, и трекер снова ждёт следующую мини-игру (в режиме `wait`).
   Игра также завершается, если поле опустело или открывается; ждать исчезновения
   левой панели не нужно.
8. **Alt+Tab / свёрнутая Dota:** анализ пропускается, мышь освобождается, сетка
   прячется. При возврате в Dota наблюдение продолжается; если шла мини-игра,
   сессия остаётся на паузе — нажми **F8**, чтобы продолжить. Если окно Dota
   закрыто или свёрнуто, захват останавливается и трекер снова ждёт окно Dota 2.

### Режимы отображения

Режим переключается пунктом **3** меню по кругу или ключом `display_mode`
в `config.json`:

- **`window`** — отдельное окно-схема Dark Carnival 4×6 поверх игры.
- **`overlay`** — ESP-оверлей: прозрачные метки рисуются прямо поверх
  клиентской области Dota 2. Работает в безрамочном и оконном режиме;
  эксклюзивный полноэкранный режим **не поддерживается** — оверлей не виден,
  используй безрамочный/оконный. Окно слоистое, всегда поверх игры, клики
  проходят сквозь него в игру, фокус оно не забирает и исключается из захвата
  экрана (`WDA_EXCLUDEFROMCAPTURE`).
- **`both`** (по умолчанию) — окно-схема и ESP-оверлей одновременно.

**Что показывает ESP-оверлей.** Ящики отслеживаются в текущем кадре отдельным
трекером `crate_tracker.py`, который следует за движением камеры (сдвиг, зум,
поворот), поэтому метки остаются привязаны к ящикам; если в зоне камеры не
видно ни одного ящика, оверлей исчезает. Содержимое показывается прямо над
ящиками: **♥** (сердце) и **500** (большой мешок) уже во время перемешивания —
по текущей отслеживаемой карте; после 7 волн подсвечиваются **топ-3** выбора
с номером. Низкая уверенность помечается **«?»**, открытые ящики приглушаются
и перечёркиваются крестиком; слоты с `OTHER`/`UNKNOWN` получают только лёгкий
контур без подписи. Логика распознавания та же (`Session` / `Watcher`),
`crate_tracker.py` нужен только для позиционирования меток.

Оверлей перерисовывает холст, только когда метки изменились (координаты с
точностью до пикселя, подписи, выбор, открытые ящики, HUD); тот же результат —
без перерисовки. Трекер ящиков запускается только в игровых фазах (показ лута,
перемешивание, пауза после волн, открытие) с частотой около 30 Гц; в ожидании и
вне игры он не работает.

Схема всегда поверх окон. Windows 10 2004+ позволяет исключать её из захвата;
если консоль предупреждает, что это не удалось, вынеси сетку за пределы поля.
Распознавание рассчитано на русский и английский интерфейс и обычный масштаб 16:9;
небольшой зум HUD (0.90–1.10) учтён в автостарте, но точность геометрии ядра при
зуме не настраивалась. Калибровка в меню убрана и при другом масштабе/разрешении
выполняется только вручную через `client_w`, `client_h`, `corners` в `config.json`
(для разработчиков) — не полагайся на результат вслепую.

### Меню

Шапка показывает статус окна Dota 2, способ захвата, текущий режим отображения
и состояние блокировки мыши.

| Пункт | Действие |
|---|---|
| **1** | Запустить трекер (фоновый режим) |
| **2** | Блокировка мыши: вкл. / выкл. |
| **3** | Отображение (циклически: окно поверх игры → поверх Dota (ESP) → оба (окно + ESP)) |
| **0** | Выход |

Меню намеренно короткое: проверка на записи, быстрый анализ видео, калибровка,
выбор способа захвата и поведение после игры из меню и CLI убраны. `capture`
и `after_game` при необходимости задаются вручную в `config.json`.

## Настройки `config.json`

Настройки хранятся в пользовательской папке, а не рядом с bat/exe:

- Windows: `%APPDATA%\DarkCarnival\config.json` (папка создаётся автоматически);
- не-Windows: `$XDG_CONFIG_HOME/DarkCarnival/config.json` или
  `~/.config/DarkCarnival/config.json`.

Файл в `%APPDATA%` не попадает в Git. Создаётся при первом сохранении
(переключение блокировки мыши в меню, перемещение сетки и т. п.). Перед ручным
редактированием закрой трекер; JSON не поддерживает комментарии. Нет файла —
используются значения программы.

При первом запуске/загрузке старый `config.json` рядом с bat/exe автоматически
переносится в новую папку. Старый файл при этом не удаляется, но больше не
используется и не перезаписывается. В репозитории `config.json` не хранится
(он в `.gitignore`); значения по умолчанию заданы в `darkcarnival/config.py`.

| Ключ | Значение / назначение |
|---|---|
| `lock_mouse` | `true` — блокировать мышь в живом режиме; `false` — только наблюдать (переключается пунктом 2 меню) |
| `max_mouse_lock_s` | `30` — предельное время блокировки в секундах (от старта) |
| `bursts_per_game` | `7` — число волн до авто-паузы |
| `background` | `true` — оставлен для совместимости; `false` больше не отключает ожидание и условие старта |
| `display_mode` | `"both"` — окно + ESP; `"window"` — только окно-схема; `"overlay"` — только ESP поверх Dota (переключается пунктом 3 меню) |
| `loot_counts` | `{"big": 12, "heart": 1}` — сколько мешков 500 и сердец в раздаче (так в обеих записях) |
| `after_game` | `"wait"` — ждать следующую игру; `"exit"` — выйти; `"menu"` — вернуться в меню (только через файл) |
| `close_after_unlock_s` | `60` — резервное завершение текущей сессии после разблокировки, с |
| `check_updates` | `true` — фоновая проверка обновлений на GitHub при запуске; `false` — выключить (также `DC_NO_UPDATE_CHECK=1` / `DC_UPDATE_CHECK=0`) |
| `capture` | `"auto"` — bettercam с переходом на mss при сбое; `"mss"` / `"bettercam"` — вручную (только через файл) |
| `grid_x` / `grid_y` | Сохранённые координаты окна-сетки на рабочем столе; меняются при перетаскивании |

Также читаются параметры окна, частоты захвата и калибровки: `window_title`
(`"Dota 2"`), `fps` (`60`), `client_w`, `client_h` и `corners` — центры крышек
четырёх угловых ящиков (верхний левый, верхний правый, нижний левый, нижний
правый) в пикселях клиентской области, эталон 1440×810 / 16:9. Калибровки
в меню нет: менять `client_w`, `client_h` и `corners` вручную имеет смысл
только разработчикам.

## Проверка и точность

Проверка на записях, быстрый анализ и калибровка убраны из меню и CLI.
Точность на произвольной записи не гарантируется. Результаты на двух эталонных
записях (разметка вручную):

| Запись | Старт (смена таймера) | Показ лута | Волны | Итог | Разблокировка |
|---|---|---|---|---|---|
| 1 (21.12, 42.8 с) | 2.13 с (таймер сменился в 1.95 с, лут виден с 4.3 с) | 24/24 | 7/7, 70/70 пар | 24/24 | 21.15 с |
| 2 (22.12, 48.6 с, много героев на поле) | 6.15 с (смена в 6.03 с, лут с 7.17 с) | 24/24 | 7/7, 70/70 пар | 24/24 | 24.98 с |

В v1.3.0 старт на эталонах срабатывает примерно на 0.05–0.10 с раньше
(2.13 → ~2.05 с, 6.15 → ~6.07 с): таймер в `ARMED` проверяется на каждом кадре.

Матрица устойчивости (12–60 к/с, случайная потеря 50–67 % кадров, 720p/1080p,
яркость ±15 %): 28 прогонов, 27 точно; в одном (запись 2, потеря 67 % кадров)
две ошибки последней волны — оба слота помечены «?». Отрезки без старта игры
(обратный отсчёт, конец игры, нет панели) не запускают ни игру, ни блокировку.
На трёх играх от 24.12 при 720p30 перемешивание даёт 70/70 пар.
На английском интерфейсе полная игра проверена: показ лута 24/24, волны 7/7.
В стресс-тестах на клипах с искажениями — 0 ошибок без пометки «?».

Старт в фоновом режиме требует совпадения **в одном кадре** подтверждённой
панели «ИГРА В ЯЩИКИ» / «MYSTERY SHUFFLE» и смены верхнего таймера с цифр на
«САЙДШОУ N» / «SIDESHOW N»; запасного старта по луту нет. Рабочий стол, табло
после игры, другие мини-игры («ЗА КУЛИСАМИ», «ЗАДАНИЯ» / «OBJECTIVES») трекер
не запускают и мышь не блокируют.

### Устойчивость (v1.2.5)

- **Автостарт и зум.** Панели «ИГРА В ЯЩИКИ» / «MYSTERY SHUFFLE» ищутся
  шаблонами на масштабах 0.90–1.10 с шагом 0.025 (шаблоны закэшированы, есть
  ранний выход), для верхнего таймера добавлен fallback 0.90–0.975. Небольшой
  зум HUD (например, 0.95 + 720p + шум) больше не ломает автостарт; чужие
  панели по-прежнему отклоняются, обычные тайминги старта не меняются.
  Английский баннер `BEGIN` распознаётся вместе с русским «НАЧАЛИ».
- **Показ лута и уверенность.** Допуск привязки золота расширен вниз и в стороны,
  а компактные компоненты кучи суммируются (помогает, если лут чуть ниже сетки
  крышек или разрезан травой); метрики на эталонах не изменились. Сердце
  проверяется по компактности и площади красного пятна: крупные красные
  препятствия больше не перехватывают ♥, а несколько или отсутствие сердец дают
  низкую уверенность. Инородный окклюдер над слотом ограничивает уверенность
  ≤0.3; приоритет 12 больших мешков помечает неоднозначные слоты; слабые волны
  с малым запасом или качеством отклоняются и снижают уверенность карты до ≤0.35
  — честное «?» вместо уверенной ошибки.
- **Открытия ящиков.** Занятость и HSV-признаки отличают героя на целом ящике
  (цветные/насыщенные пиксели не копят пустоту) от настоящего разбитого ящика
  (тёмный малокрасочный пустой пьедестал, удержание ~0.25 с); яркая вспышка и
  чёрные кадры игнорируются, повторное закрытие требует 0.70 с. На записях
  2, 4, 5, 6 и RU/EN — 0 ложных открытий от героя; реальные открытия совпадают.

### Автокалибровка арены и адаптивная сетка (v1.3.0, config-first)

- Когда сетка из `config.json` не видит лут (новая арена, другое кадрирование
  камеры), трекер сам подгоняет решётку 4×6: на показе лута — по доскам
  пьедесталов → кучам лута (гейты: inliers ≥ 20, rms ≤ 5 px, стабильность),
  на сбросе / поле — по решётке крышек → поле волн. Идентификаторы слотов
  переносятся, `BurstDecoder.set_grid` перестраивается на новую сетку.
- Если сетка конфига работает (обычная арена, эталоны), автокалибровка
  выключена и молчит — поведение не отличается от прежнего.
- Запись 12-03-03 (новая арена; раньше 0/24 и 0 волн): показ **24/24**,
  **5/7 волн** (волны 3–7 — точные пары с разметкой, 50/50 пар), итог 24/24
  против декодированных волн. Пропущенные волны 1–2 пересекаются с панорамой
  камеры — все слоты честно помечены низкой уверенностью
  (`wrong_unflagged = 0`), ложного цикла перезапуска нет.
- Ограничение: волны с движением камеры и непрерывно движущаяся камера
  (`14-04-59`) по-прежнему требуют динамической регистрации по кадрам.
  Автокалибровка запускается, только если сетка конфига видит хоть какой-то
  лут (`loot_seen ≥ 4`), иначе — обычный откат.

### Надёжность автоактивации (v1.3.0)

- Панель проверяется каждые 0.25 с, таймер в `ARMED` — на каждом кадре,
  захват в `ARMED` — до 60 к/с. Это ловит даже `TITLE` длиной 2 кадра
  (33 мс при 60 к/с).
- После ложного старта — пауза повтора 6 с и требование свежего состояния
  таймера / исчезновения панели: залипшая панель больше не даёт быстрый цикл
  перезапусков. Следующая обычная игра после «Спасайтесь!» / «Escape!»
  стартует без задержки.
- Время старта на эталонных записях стало раньше примерно на 0.05–0.10 с.

### Глобальное распределение лута (v1.3.0)

- Единый большой счёт для мешков (золото + доля `full_gold` − штраф за
  окклюзию), точный выбор топ-12 больших мешков и проверка компактности
  сердца.
- Несколько сердец, отсутствие сердца или окклюзия дают низкую уверенность;
  недостача сначала поглощается окклюдированными слотами (никогда не
  форсируется), видимое пограничное продвижение ограничено уверенностью
  0.35. На обычных записях 24/24 без изменений, на стресс-клипах
  `wrong_unflagged = 0`.

### Известные ограничения

- Новые арены и сдвинутая камера теперь частично поддерживаются
  автокалибровкой (12-03-03: 24/24 показ, 5/7 волн, 0 ошибок без пометки),
  но волны с панорамированием и непрерывно движущаяся камера (`14-04-59`)
  по-прежнему требуют динамической регистрации по кадрам; автокалибровка
  запускается, только если сетка конфига видит лут (`loot_seen ≥ 4`).
- При ≥4 постоянных препятствиях во время перемешивания декодирование волн может
  блокироваться; сомнительные слоты при этом честно помечаются «?».
- На стресс-клипе с зумом 0.95 старт срабатывает корректно, но точность геометрии
  core vision при зуме не настроена.

Для сообщения об ошибке приложи журнал консоли, время проблемного момента,
разрешение, способ захвата (`capture`) и `config.json` без личных данных.

Для разработчиков (тесты ядра): `python -m unittest discover -s tests -v`.

## FAQ

**Dota запущена от администратора?** Запусти bat также от администратора;
это важно и для блокировки, и для F8. Обычно повышать права не требуется.

**Чёрный экран / сетка застыла или не появляется?** Убедись, что Dota запущена
в оконном или безрамочном режиме, окно Dota 2 не свёрнуто и находится на переднем
плане: при потере фокуса (Alt+Tab) трекер специально приостанавливает анализ,
освобождает мышь и прячет сетку. Если проблема в захвате, установи
`"capture": "mss"` в `config.json` и перезапусти трекер.

**Не видно ESP-оверлея?** Оверлей работает только в безрамочном или оконном
режиме Dota 2; в эксклюзивном полноэкранном режиме он не отображается. Также
проверь, что в `display_mode` стоит `overlay` или `both` (пункт 3 меню) и в
консоли нет предупреждения о том, что оверлей недоступен или не исключён из
захвата.

**`comtypes ... access violation`?** Выбора захвата в меню больше нет: установи
`"capture": "mss"` в `config.json` и перезапусти трекер.

**Трекер не стартует на мини-игре?** Старт срабатывает только для «Игры в ящики»
(русская панель «ИГРА В ЯЩИКИ», английская — «MYSTERY SHUFFLE»), когда в одном
кадре видна панель и верхний таймер «САЙДШОУ N» / «SIDESHOW N» сменился с цифр
на одну надпись. Другие мини-игры («ЗА КУЛИСАМИ», «ЗАДАНИЯ» / «OBJECTIVES»),
табло после игры и рабочий стол трекер не запускают. Также проверь, что
Dota 2 — активное окно на переднем плане.

**Другой масштаб или разрешение?** Небольшой зум HUD (0.90–1.10) учтён в
автостарте, но точность геометрии ядра при зуме не настраивалась. Калибровки в
меню больше нет: `client_w`, `client_h` и `corners` в `config.json` правятся
вручную (для разработчиков); без этого распознавание может ошибаться.

**Камера продолжает двигаться при блокировке?** Сразу **F8**, затем отключи
блокировку через **меню 2** или `"lock_mouse": false` в `config.json`. Сообщи
версию Windows / Dota и способ запуска; подавление raw input не гарантируется.
Не проверяй это в ответственной игре.

**Windows SmartScreen предупреждает об exe?** Самосборный exe не подписан.
Проверь источник, тег и содержимое проекта; при сомнении используй исходники
и bat. Не отключай SmartScreen или антивирус ради запуска.

**Установка не прошла?** Посмотри сообщение перед паузой: проверь интернет,
Python 3.10+ x64, Tcl/Tk и доступ на запись. Закрой старую консоль после установки
Python и повтори `install.bat`. Настройки в `%APPDATA%\DarkCarnival\config.json`
при восстановлении не удаляются. Если Python ставить не хочется, используй
готовый `DarkCarnival.exe`.

## Публикация релиза

После первого push тег **`v1.3.0`** запускает Windows-тесты на Python 3.12 и 3.13,
затем сборку exe на 3.13 и публикацию `DarkCarnival.exe` + `DarkCarnival.zip`
в GitHub Release. Zip — исходники отмеченного тегом коммита.
Workflow **не проверен до первого push**; до распространения exe проверь его
на Windows без установленного Python, включая окно, захват, F8 и пути с кириллицей.

## English

Dark Carnival tracks the heart and large 500-value bags through the Dota
“Игра в ящики” shuffle and displays the top three picks in a separate 4×6 grid
and/or as transparent markers drawn directly over the crates in Dota 2
(ESP overlay). Both modes are enabled by default (`display_mode: "both"`).
Display modes: `window` (4×6 grid window), `overlay` (click-through, topmost,
non-activating ESP overlay over the Dota client area, excluded from screen
capture; works in borderless/windowed mode, exclusive fullscreen is not
supported), `both` (window + overlay). The overlay tracks crates per frame
(`crate_tracker.py`, follows pan/zoom/rotation/shift) and disappears when no
crates are visible; it shows ♥ / 500 labels during the shuffle by the current
tracked map, highlights the top-3 picks after 7 waves, marks low confidence
with “?” and dims/crosses out opened crates; slots with OTHER/UNKNOWN get only
a subtle outline. Recognition logic is unchanged (`Session` / `Watcher`).

**Confidence indicator (v1.2.4).** Confidence comes from the session’s
`slot_conf`. In the grid, every ♥/500 slot shows a percent and a colored bar
(green ≥80 %, gold ≥60 %, red <60 %); below 60 % it stays “?”. Top-3 picks show
the percent (e.g. `♥ #7 94%`), and stats show the average `уверенность NN%`.
In the ESP overlay the label includes the percent (`♥ 94%` / `500 82%`) with a
thin confidence bar under the crate; colors and “?” follow the same rules.
No percents are shown in the REVEAL preview.

**Update check at startup (v1.2.4).** On launch the app silently queries the
latest GitHub Release (`lamuerteq/DarkCarnival/releases/latest`) in a background
thread with a short timeout: startup is never blocked, and offline/network
errors fail silently. If a newer version exists, a yellow notice
`Доступно обновление: vX (у вас vY) — URL` appears in the banner and console.
Disable with `check_updates: false` in `config.json` or the environment
variables `DC_NO_UPDATE_CHECK=1` / `DC_UPDATE_CHECK=0`; `DC_UPDATE_API` is an
optional internal API-URL override (tests/mirrors).

**Reliability and performance (v1.2.4).** Watcher/Session CPU use dropped by
20–32 % (REVEAL ~24→14 ms): loot metrics update at ~20 Hz with an optimized
path, camera-motion work is skipped when the camera is settled, and
BurstDecoder and steady-mode tracking are faster (~1.3–1.9×); accuracy on the
reference recordings is unchanged. A false END from the cursor hovering over
the timer is fixed (END needs ≥6 glyphs plus a 0.3 s hold); TITLE timer polling
is 0.06 s and robust at 30 fps. At 30 fps the shuffle now completes the lone
pair correctly (`(9,16)` in wave 4) with fewer confidence-taint false “?” on
same-class swaps — 70/70 pairs at 720p30; Russian and English UI supported.

**Start, zoom and English UI (v1.2.5).** The English `BEGIN` announcement
banner is recognized alongside Russian «НАЧАЛИ»; a full English-UI game is
verified at 24/24 reveal and 7/7 waves. Panel templates for both UIs are matched
at HUD scales 0.90–1.10 in 0.025 steps (cached, with early exit), and the timer
ROI falls back over 0.90–0.975. Slight HUD zoom (e.g. 0.95 + 720p + noise) no
longer breaks auto-start; wrong panels are still rejected, and normal start
timings are unchanged.

**Reveal confidence and openings (v1.2.5).** Loot anchoring tolerates a wider
downward/horizontal offset and sums compact gold components (loot slightly
below the lid grid or split by grass); metrics on the reference clips are
unchanged. Heart validation uses red-blob compactness/area, so huge red
obstacles cannot hijack ♥, while multiple or missing hearts get low confidence.
Foreign-occluder detection caps slot confidence at ≤0.3; the 12-bag count prior
flags ambiguous slots; low-margin/low-quality waves are rejected and taint map
confidence to ≤0.35 — an honest “?” instead of a confident wrong slot. Stress
tests on augmented clips show 0 wrong-unflagged slots. Opening detection uses
occupancy plus HSV features: colorful/saturated pixels from a hero over an
intact crate do not accumulate emptiness, whereas a real broken crate leaves a
dark, low-saturation empty pedestal held ~0.25 s; bright flashes/black frames
are ignored and re-close requires 0.70 s. Replays 2/4/5/6 and RU/EN show 0 false
hero opens, with real picks aligned.

**Arena auto-calibration and adaptive grid (v1.3.0, config-first).** When the
grid from `config.json` does not see loot (new arena / different camera
framing), the tracker fits a 4×6 lattice automatically: on reveal from
pedestal boards → loot piles (gates: inliers ≥ 20, rms ≤ 5 px, stability),
on drop/field from the crate-lid lattice → field grid. Slot identities are
transferred and `BurstDecoder.set_grid` is rebuilt for the new grid. If the
config grid works (normal arena, references), auto-calibration stays off and
silent — stock behavior is unchanged. On replay 12-03-03 (new arena,
previously 0/24, 0 waves): reveal **24/24**, **5/7 waves** (GT waves 3–7
exact pairs, 50/50 pairs), final 24/24 against the decoded waves; missed
waves 1–2 overlap the camera pan, so all slots are honestly flagged low
confidence (`wrong_unflagged = 0`) with no false-start loop. Auto probing
requires the config grid to see some loot (`loot_seen ≥ 4`), otherwise stock
fallback applies.

**Reliable auto-activation (v1.3.0).** Panel checks run every 0.25 s, the
timer is evaluated on every frame in ARMED, and capture goes up to 60 fps in
ARMED — catching even a 2-frame (33 ms) `TITLE`. After a false-start abort
there is a 6 s retry cooldown plus a requirement for a fresh timer state /
panel disappearance, so a lingering panel no longer causes a rapid re-trigger
loop; the next normal game after “Спасайтесь!” / “Escape!” starts promptly.
Start times on the references became ~0.05–0.10 s earlier.

**Global loot assignment (v1.3.0).** A combined big score (gold + `full_gold`
ratio − occlusion penalty), exact top-12 big-bag selection and heart
compactness validation. Multiple/missing/occluded hearts yield low confidence;
a deficit is absorbed by occluded slots first (never forced), and visible
borderline promotion is capped at confidence 0.35. Normal 24/24 is unchanged,
and stress clips show `wrong_unflagged = 0`.

**Known limitations.** New arenas and a shifted camera are now partially
supported by auto-calibration (12-03-03: 24/24 reveal, 5/7 waves, 0
wrong-unflagged), but bursts overlapping camera motion and a continuously
moving camera (`14-04-59`) still need dynamic per-frame registration;
auto-calibration only runs when the config grid sees some loot
(`loot_seen ≥ 4`), otherwise stock fallback applies. With ≥4 persistent
obstacles during the shuffle, wave decoding may be blocked (ambiguity is
honestly flagged). The 0.95-zoom stress clip triggers correctly, but core
vision geometry accuracy under zoom is not tuned.
Windows (self-contained exe or source with Python 3.10+); Russian and English UI. Screen pixels only: no game-memory access,
injection, auto-clicking or automated input. It only **blocks the user's mouse**
during reveal/shuffle; **F8 releases immediately**, with a 30-second limit and a
2-second watchdog.

Capture is **Dota-only**: the tracker waits for the Dota 2 window, captures just
its client area (no full-screen fallback), and processes frames only while Dota 2
is the foreground active window. The console/menu status uses `game_presence`:
“найдено WxH” (usable window), “найдена (свёрнута)” (minimized), “запущена
(окно ещё не на экране)” (game process running, window not ready), “не найдено
(запусти игру)” (not found); startup waiting prints these messages instead of
only “не найдено”. Alt-Tabbing away or minimizing skips/pauses
analysis, releases the mouse and hides the grid; returning resumes observation
(a mid-game session stays paused until F8). Background start is a strict
**conjunction in the same frame**: the strictly verified side panel is visible —
“ИГРА В ЯЩИКИ” in the Russian UI or “MYSTERY SHUFFLE” in the English UI (both
words checked) — and the top timer changes from the countdown (digits,
“САЙДШОУ N” / “SIDESHOW N” + 0:20) to the title-only phase. There is no
loot-based fallback: the desktop, post-game scoreboard and other mini-games
(“ЗА КУЛИСАМИ”, “ЗАДАНИЯ” / “OBJECTIVES”) never start tracking or lock the
mouse. The session ends when the top banner shows “САЙДШОУ N” + “Спасайтесь!”
(“SIDESHOW N” + “Escape!” in English) or the field empties / opens, hiding the
grid and returning to waiting in `wait` mode.

The console menu has four items: **1** — start tracker (background mode),
**2** — toggle mouse lock, **3** — cycle display mode (window → overlay (ESP) →
both), **0** — exit. The banner shows Dota 2 window status and the current
display mode; the old tagline was removed from it. Video playback tests, quick analysis,
calibration, capture and after-game toggles were removed from the menu/CLI;
`capture`, `after_game` and `display_mode` stay in `config.json` (set
`"capture": "mss"` if bettercam/comtypes fails). Use borderless/windowed
Dota. Tests are developer-only and not in the menu.

**Distribution and launch.** `DarkCarnival.exe` is a self-contained PyInstaller
onefile build (Python, OpenCV, Tk and bettercam bundled): no Python installation
and no installer needed — run it with one click (keep it in a writable folder,
not Program Files). Source launch via `install.bat` / `DarkCarnival.bat` /
`DarkCarnival_fon.bat` is still supported (the desktop shortcut is created by
`install.bat`). The unsigned exe build and the release workflow require Windows
validation.

**Config location.** Settings are stored per user, not next to the bat/exe:
`%APPDATA%\DarkCarnival\config.json` on Windows (created automatically); on
non-Windows `$XDG_CONFIG_HOME/DarkCarnival/config.json` or
`~/.config/DarkCarnival/config.json`. On first run/load a legacy `config.json`
next to the bat/exe is migrated automatically; the legacy file is left in place
but no longer used or written. No `config.json` is stored in the repository
(it is gitignored); defaults live in `darkcarnival/config.py`.

**Performance details.** The ESP overlay redraws only when markers change
(pixel-rounded positions, labels, picks, opened crates, HUD); identical frames
skip the redraw. The crate tracker runs only in game phases (loot reveal,
shuffle, post-wave pause, opening) at ~30 Hz, not while idle or outside the
game. Since v1.2.4 Watcher/Session CPU use is down 20–32 % (REVEAL ~24→14 ms):
loot metrics update at ~20 Hz, camera motion is skipped when settled,
BurstDecoder and steady-mode tracking are faster (~1.3–1.9×), and accuracy on
references is unchanged. After 7 waves the map is frozen: crate contents never
change after the shuffle finishes, only opened/disappeared crates are tracked,
and the mouse is released. Fail-silent startup update checks
(`check_updates`, `DC_NO_UPDATE_CHECK=1`, `DC_UPDATE_CHECK=0`) run in the
background and never block launch; new arenas and moving camera are only
partially supported via config-first auto-calibration (see v1.3.0 notes).
MIT license, copyright 2026 muerte.
