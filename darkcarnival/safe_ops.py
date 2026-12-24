"""Безопасные обёртки для внешних вызовов: журнал + запасной результат.

Аддитивный слой: при успехе возвращается ровно тот же результат, что и у
исходного вызова, без побочных эффектов. При исключении (только ``Exception``,
не ``BaseException``) пишется запись в журнал и возвращается запасное значение.

Модули ``capture`` и ``config`` вызываются через атрибуты модулей в момент
вызова, поэтому monkeypatch в тестах (``darkcarnival.capture.find_game_window``,
``darkcarnival.main.cfgmod.load`` и т.п.) продолжает перехватывать вызовы.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from . import capture
from . import config as cfgmod
from .logging_setup import get_logger

logger = get_logger(__name__)


def _callable_name(fn: Any) -> str:
    """Имя функции для сообщения в журнале (никогда не бросает исключений)."""
    for attr in ('__name__', '__qualname__'):
        try:
            name = getattr(fn, attr, None)
        except Exception:
            name = None
        if name:
            return str(name)
    try:
        return repr(fn)
    except Exception:
        return '<callable>'


def _log_exception(target: Any, message: str, *args: Any) -> None:
    """Записать exception в target (logger или имя); сбой журнала не критичен."""
    try:
        log = logger if target is None else (
            logging.getLogger(target) if isinstance(target, str) else target)
        log.exception(message, *args)
    except Exception:
        pass


def _log_warning(message: str, *args: Any) -> None:
    """Записать warning в журнал модуля; сбой журнала не критичен."""
    try:
        logger.warning(message, *args, exc_info=True)
    except Exception:
        pass


def safe_call(fn: Callable[..., Any], *args: Any, default: Any = None,
              log: Any = None, **kwargs: Any) -> Any:
    """Вызвать ``fn(*args, **kwargs)``; при ``Exception`` — лог и ``default``.

    Успешный путь возвращает точный результат ``fn`` без дополнительных
    действий. При ошибке пишется ``logger.exception('safe_call %s failed', name)``
    (в ``log``, если передан логгер или его имя, иначе в логгер модуля).
    """
    try:
        return fn(*args, **kwargs)
    except Exception:
        _log_exception(log, 'safe_call %s failed', _callable_name(fn))
        return default


def safe_find_game_window(title_part: str = 'Dota 2') -> Any:
    """Обёртка над ``capture.find_game_window``: при ошибке None + warning."""
    try:
        return capture.find_game_window(title_part)
    except Exception:
        _log_warning('safe_find_game_window failed')
        return None


def safe_game_presence(title_part: str = 'Dota 2') -> str:
    """Обёртка над ``capture.game_presence``: при ошибке 'none' + warning."""
    try:
        return capture.game_presence(title_part)
    except Exception:
        _log_warning('safe_game_presence failed')
        return 'none'


def safe_window_active(hwnd: Any) -> bool:
    """Обёртка над ``capture.window_active``: при ошибке False + warning."""
    try:
        return capture.window_active(hwnd)
    except Exception:
        _log_warning('safe_window_active failed')
        return False


def safe_load_config(base_dir: Any = None) -> dict:
    """Обёртка над ``config.load``: при ошибке лог и ``config.default_config()``.

    При успехе возвращает точный словарь из ``config.load(base_dir)``.
    """
    try:
        return cfgmod.load(base_dir)
    except Exception:
        _log_exception(None, 'safe_load_config failed; using default config')
        try:
            return cfgmod.default_config()
        except Exception:
            _log_exception(None, 'safe_load_config: default_config failed')
            return {}


def safe_save_config(base_dir: Any, cfg: Any) -> bool:
    """Обёртка над ``config.save``: True при успехе, False при ошибке (без raise)."""
    try:
        cfgmod.save(base_dir, cfg)
        return True
    except Exception:
        _log_exception(None, 'safe_save_config failed')
        return False
