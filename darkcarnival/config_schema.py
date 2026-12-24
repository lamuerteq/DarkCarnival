"""Типизированная схема пользовательского config.json (аддитивный слой).

Модуль не заменяет darkcarnival.config: рантайм по-прежнему читает и пишет
config.json через config.load/config.save. Здесь только типизированное
представление AppConfig и безопасный разбор сырых данных:

* отсутствующие и неизвестные ключи игнорируются;
* значения неверного типа заменяются значением по умолчанию;
* display_mode/after_game нормализуются так же, как в config.py;
* старые конфиги (version < 3) проходят те же миграции, что в
  config._apply_loaded;
* version в результате всегда равен текущей версии схемы (как после
  config.load, который не копирует version из файла).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from . import config as _config
from . import vision as _vision

__all__ = [
    'AppConfig', 'as_defaults', 'from_dict', 'load_typed', 'to_dict',
    'validate_config',
]

_DEFAULT_LOOT_COUNTS: dict[str, int] = {'big': 12, 'heart': 1}
_LOOT_KEYS = ('big', 'heart')


@dataclass
class AppConfig:
    """Типизированные поля config.json (порядок и умолчания = default_config())."""

    version: int = 3
    window_title: str = 'Dota 2'
    fps: int = 60
    capture: str = 'auto'
    client_w: int = _vision.REF_W
    client_h: int = _vision.REF_H
    corners: list[list[float]] = field(
        default_factory=lambda: [list(p) for p in _vision.REF_CORNERS])
    lock_mouse: bool = True
    max_mouse_lock_s: float = 30.0
    bursts_per_game: int = 7
    after_game: str = 'wait'
    close_after_unlock_s: float = 60.0
    background: bool = True
    display_mode: str = 'both'
    loot_counts: dict[str, int] = field(
        default_factory=lambda: dict(_DEFAULT_LOOT_COUNTS))
    grid_x: int | None = None
    grid_y: int | None = None
    check_updates: bool = True


def as_defaults() -> AppConfig:
    """Новый AppConfig со значениями по умолчанию из config.default_config()."""
    return AppConfig()


def _is_int(value: Any) -> bool:
    """True только для int (bool — не int, хотя в Python bool его подкласс)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_float(value: Any) -> float | None:
    """Конечное число (int/float, не bool) как float; иначе None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except (OverflowError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _norm_after_game(value: Any) -> str:
    """Как config._after_game_mode: str strip/lower, неизвестное -> 'wait'."""
    if isinstance(value, str):
        mode = value.strip().lower()
        if mode in _config.AFTER_GAME_MODES:
            return mode
    return _config.DEFAULT_AFTER_GAME


def _norm_display_mode(value: Any) -> str:
    """Как config._display_mode: точное совпадение, неизвестное -> 'both'."""
    if isinstance(value, str) and value in _config.DISPLAY_MODES:
        return value
    return _config.DEFAULT_DISPLAY_MODE


def _raw_version(data: Mapping[str, Any]) -> int:
    """Версия из сырых данных для миграции; мусор трактуется как старая (1)."""
    try:
        return int(data.get('version', 1) or 1)
    except (TypeError, ValueError, OverflowError):
        return 1


def _as_int(data: Mapping[str, Any], key: str, default: int) -> int:
    value = data.get(key, default)
    return value if _is_int(value) else default


def _as_opt_int(value: Any) -> int | None:
    return value if _is_int(value) else None


def _as_float(data: Mapping[str, Any], key: str, default: float) -> float:
    value = _finite_float(data.get(key, default))
    return default if value is None else value


def _as_bool(data: Mapping[str, Any], key: str, default: bool) -> bool:
    value = data.get(key, default)
    return value if isinstance(value, bool) else default


def _as_str(data: Mapping[str, Any], key: str, default: str) -> str:
    value = data.get(key, default)
    return value if isinstance(value, str) else default


def _default_corners() -> list[list[float]]:
    return [list(p) for p in _vision.REF_CORNERS]


def _as_corners(value: Any) -> list[list[float]]:
    """4 точки [x, y] с конечными числами; иначе умолчание целиком."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return _default_corners()
    result: list[list[float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return _default_corners()
        x = _finite_float(point[0])
        y = _finite_float(point[1])
        if x is None or y is None:
            return _default_corners()
        result.append([x, y])
    return result


def _as_loot_counts(value: Any) -> dict[str, int]:
    """Известные ключи loot_counts с int-значениями; остальное -> умолчания."""
    result = dict(_DEFAULT_LOOT_COUNTS)
    if isinstance(value, Mapping):
        for key in _LOOT_KEYS:
            raw = value.get(key, result[key])
            if _is_int(raw):
                result[key] = raw
    return result


def from_dict(data: Mapping[str, Any] | None) -> AppConfig:
    """Собрать AppConfig из сырого словаря (мусор/пропуски -> умолчания).

    Неизвестные ключи отбрасываются, значения неверного типа заменяются
    умолчанием, display_mode/after_game нормализуются, старые конфиги
    (version < 3) мигрируют так же, как в config._apply_loaded.
    """
    defaults = AppConfig()
    if not isinstance(data, Mapping):
        return defaults

    after_game = _norm_after_game(data.get('after_game'))
    display_mode = _norm_display_mode(data.get('display_mode'))
    max_mouse_lock_s = _as_float(
        data, 'max_mouse_lock_s', defaults.max_mouse_lock_s)
    if _raw_version(data) < 3:
        # Те же миграции, что в config._apply_loaded для старых конфигов.
        if after_game == 'exit':
            after_game = 'wait'
        if max_mouse_lock_s == 25.0:
            max_mouse_lock_s = 30.0

    return AppConfig(
        version=defaults.version,
        window_title=_as_str(data, 'window_title', defaults.window_title),
        fps=_as_int(data, 'fps', defaults.fps),
        capture=_as_str(data, 'capture', defaults.capture),
        client_w=_as_int(data, 'client_w', defaults.client_w),
        client_h=_as_int(data, 'client_h', defaults.client_h),
        corners=_as_corners(data.get('corners')),
        lock_mouse=_as_bool(data, 'lock_mouse', defaults.lock_mouse),
        max_mouse_lock_s=max_mouse_lock_s,
        bursts_per_game=_as_int(
            data, 'bursts_per_game', defaults.bursts_per_game),
        after_game=after_game,
        close_after_unlock_s=_as_float(
            data, 'close_after_unlock_s', defaults.close_after_unlock_s),
        background=_as_bool(data, 'background', defaults.background),
        display_mode=display_mode,
        loot_counts=_as_loot_counts(data.get('loot_counts')),
        grid_x=_as_opt_int(data.get('grid_x')),
        grid_y=_as_opt_int(data.get('grid_y')),
        check_updates=_as_bool(data, 'check_updates', defaults.check_updates),
    )


def to_dict(cfg: AppConfig) -> dict[str, Any]:
    """JSON-совместимый dict из AppConfig (ключи в порядке default_config())."""
    return asdict(cfg)


def validate_config(cfg: Mapping[str, Any] | None) -> AppConfig:
    """Проверить/нормализовать сырой конфиг (синоним from_dict)."""
    return from_dict(cfg)


def load_typed(base_dir: str | None = None) -> AppConfig:
    """Прочитать config.json через config.load(base_dir) и вернуть AppConfig.

    Обычно сырые данные нормализуются через from_dict. Если существующий
    config.load падает на испорченном файле (например, нечисловой version),
    возвращаются умолчания: типизированный загрузчик не должен падать.
    """
    try:
        raw = _config.load(base_dir)
    except Exception:
        return from_dict(None)
    return from_dict(raw)


if __name__ == '__main__':
    import json
    print(json.dumps(to_dict(as_defaults()), ensure_ascii=False, indent=2))
