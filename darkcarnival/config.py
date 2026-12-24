"""Настройки DarkCarnival: пользовательская папка DarkCarnival (не рядом с exe/bat)."""
from __future__ import annotations

import json
import os
from typing import Any, Mapping

from . import vision
from .constants import (
    AFTER_GAME_MODES, APP_NAME, CONFIG_NAME, DEFAULT_AFTER_GAME,
    DEFAULT_DISPLAY_MODE, DISPLAY_MODE_LABELS, DISPLAY_MODES, OLD_APP_NAME,
)

# APP_NAME, OLD_APP_NAME, CONFIG_NAME, DISPLAY_MODES, DISPLAY_MODE_LABELS,
# DEFAULT_DISPLAY_MODE, AFTER_GAME_MODES, DEFAULT_AFTER_GAME — из constants.py.


def default_config() -> dict[str, Any]:
    """Вернуть конфиг по умолчанию (все ключи и значения схемы v3)."""
    return {
        'version': 3,
        'window_title': 'Dota 2',
        'fps': 60,
        'capture': 'auto',          # auto (bettercam, при сбое mss) | mss | bettercam
        # центры крышек 4 угловых ящиков (TL, TR, BL, BR) в пикселях клиентской области
        'client_w': vision.REF_W,
        'client_h': vision.REF_H,
        'corners': [list(p) for p in vision.REF_CORNERS],
        'lock_mouse': True,
        'max_mouse_lock_s': 30.0,
        'bursts_per_game': 7,
        'after_game': 'wait',       # wait — ждать следующую игру | exit | menu
        'close_after_unlock_s': 60.0,
        'background': True,         # ждать панель «ИГРА В ЯЩИКИ» и таймер
        'display_mode': 'both',     # window (схема) | overlay (ESP поверх Dota) | both
        'loot_counts': {'big': 12, 'heart': 1},
        'grid_x': None,             # положение окна-схемы (запоминается)
        'grid_y': None,
        'check_updates': True,      # проверять обновления на GitHub при запуске
    }


def _after_game_mode(cfg: Mapping[str, Any] | None) -> str:
    """Режим после игры из конфига; неизвестный/отсутствующий -> 'wait'.

    'wait' — после игры снова ждать следующую мини-игру (поведение по
    умолчанию). Битое значение (None, '', 'bogus', 'WAIT ' и т.п.) не должно
    молча останавливать живой режим: трактуем его как 'wait'.
    """
    try:
        mode = cfg.get('after_game') if cfg is not None else None
    except Exception:
        mode = None
    if isinstance(mode, str):
        mode = mode.strip().lower()
    return mode if mode in AFTER_GAME_MODES else DEFAULT_AFTER_GAME


def _display_mode(cfg: Mapping[str, Any] | None) -> str:
    """Режим отображения из конфига; неизвестный/отсутствующий -> 'both'."""
    try:
        mode = cfg.get('display_mode') if cfg is not None else None
    except Exception:
        mode = None
    return mode if mode in DISPLAY_MODES else DEFAULT_DISPLAY_MODE


def _display_mode_label(mode: Any) -> str:
    """Человекочитаемая подпись режима отображения (неизвестный -> как 'both')."""
    if mode not in DISPLAY_MODE_LABELS:
        mode = DEFAULT_DISPLAY_MODE
    return DISPLAY_MODE_LABELS[mode]


def _cycle_display_mode(cfg: dict[str, Any]) -> str:
    """Переключить режим по кругу: window -> overlay -> both -> window.

    Мутирует cfg['display_mode'] и возвращает новый режим.
    """
    cur = _display_mode(cfg)
    nxt = DISPLAY_MODES[(DISPLAY_MODES.index(cur) + 1) % len(DISPLAY_MODES)]
    cfg['display_mode'] = nxt
    return nxt


def _user_data_dir(app_name: str) -> str:
    """Папка пользовательских данных для указанного имени приложения."""
    if os.name == 'nt':
        appdata = os.environ.get('APPDATA')
        if not appdata:
            appdata = os.path.expanduser('~\\AppData\\Roaming')
        return os.path.join(appdata, app_name)
    xdg = os.environ.get('XDG_CONFIG_HOME')
    if xdg:
        base = xdg
    else:
        base = os.path.join(os.path.expanduser('~'), '.config')
    return os.path.join(base, app_name)


def data_dir() -> str:
    """Папка пользовательских данных DarkCarnival (вне папки программы)."""
    return _user_data_dir(APP_NAME)


def old_data_dir() -> str:
    """Прежняя папка пользовательских данных (до переименования в v1.2.4)."""
    return _user_data_dir(OLD_APP_NAME)


def config_path(base_dir: str | None = None) -> str:
    """Путь к config.json в пользовательской папке (base_dir игнорируется)."""
    return os.path.join(data_dir(), CONFIG_NAME)


def _read_config(path: str) -> dict[str, Any] | None:
    """Прочитать config.json; при ошибке или не-словаре вернуть None."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _apply_loaded(cfg: dict[str, Any], data: Mapping[str, Any]) -> None:
    """Применить прочитанные данные к cfg: фильтр ключей и миграция версий."""
    for k in cfg:
        if k in data and k != 'version':
            cfg[k] = data[k]
    # Неизвестный/пустой after_game (в т.ч. null из старого файла) — это wait:
    # живой режим не должен останавливаться после первой же игры.
    cfg['after_game'] = _after_game_mode(cfg)
    if int(data.get('version', 1) or 1) < 3:
        # v1.2: фоновый режим — после игры ждать следующую; блокировка
        # начинается раньше (со смены таймера), поэтому предел 30 с.
        if cfg.get('after_game') == 'exit':
            cfg['after_game'] = 'wait'
        if float(cfg.get('max_mouse_lock_s', 30)) == 25.0:
            cfg['max_mouse_lock_s'] = 30.0


def load(base_dir: str | None = None) -> dict[str, Any]:
    """Загрузить config.json из папки пользователя (с миграцией старых файлов)."""
    cfg = default_config()
    p = config_path(base_dir)
    if os.path.exists(p):
        data = _read_config(p)
        if data is not None:
            _apply_loaded(cfg, data)
        return cfg
    # Миграция (только если нового файла ещё нет):
    # 1) прежняя пользовательская папка со старым именем приложения;
    # 2) старый config.json из папки программы (base_dir).
    data = None
    old_user = os.path.join(old_data_dir(), CONFIG_NAME)
    if old_user != p:
        data = _read_config(old_user)
    if data is None and base_dir:
        legacy = os.path.join(base_dir, CONFIG_NAME)
        if legacy != p:
            data = _read_config(legacy)
    if data is not None:
        _apply_loaded(cfg, data)
        try:
            save(base_dir, cfg)
        except Exception:
            pass
    return cfg


def save(base_dir: str | None, cfg: Mapping[str, Any]) -> None:
    """Атомарно сохранить cfg в config.json в папке пользователя."""
    p = config_path(base_dir)
    os.makedirs(data_dir(), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)
