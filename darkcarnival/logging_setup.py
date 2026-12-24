"""Настройка логирования DarkCarnival: файл в пользовательской папке + запасной stderr.

Модуль безопасен при импорте: ничего не создаёт и не настраивает до явного
вызова setup_logging(). Любые ошибки файловой системы (нет прав, диск недоступен
и т.п.) не приводят к падению программы — записи уходят в stderr через
StreamHandler, а setup_logging() всегда возвращает логгер.

Формат строки: ``время | уровень | модуль | сообщение``.
Уровень по умолчанию — INFO; DEBUG включается переменной окружения
DARKCARNIVAL_DEBUG=1 или DARKCARNIVAL_LOG_LEVEL=DEBUG.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import threading

from . import config

LOGGER_NAME = 'darkcarnival'
LOG_DIR_NAME = 'logs'
LOG_FILE_NAME = 'darkcarnival.log'
MAX_BYTES = 2_000_000
BACKUP_COUNT = 3
LOG_FORMAT = '%(asctime)s | %(levelname)s | %(name)s | %(message)s'
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
ENV_LEVEL = 'DARKCARNIVAL_LOG_LEVEL'
ENV_DEBUG = 'DARKCARNIVAL_DEBUG'

_LOCK = threading.RLock()
_HANDLER_MARK = '_darkcarnival_handler'
_STDERR_MARK = '_darkcarnival_stderr'
_TRUE_VALUES = ('1', 'true', 'yes', 'on')


class _FallbackRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """RotatingFileHandler, который при сбое записи дублирует запись в stderr.

    Штатный StreamHandler.emit() глотает ошибки записи и вызывает handleError()
    (тот печатает трейсбек «Logging error»). Здесь handleError() переопределён:
    вместо трейсбека сама запись пишется в stderr через StreamHandler, поэтому
    лог не теряется и программа не падает.
    """

    def emit(self, record):
        try:
            super().emit(record)
        except Exception:
            # Ошибка вне внутреннего try/except StreamHandler (например, ротация).
            self.handleError(record)

    def handleError(self, record):
        try:
            fallback = getattr(self, _STDERR_MARK, None)
            if fallback is None:
                fallback = logging.StreamHandler(sys.stderr)
                fallback.setFormatter(self.formatter)
                fallback.setLevel(self.level)
                setattr(self, _STDERR_MARK, fallback)
            fallback.handle(record)
        except Exception:
            pass

    def close(self):
        try:
            fallback = getattr(self, _STDERR_MARK, None)
            if fallback is not None:
                setattr(self, _STDERR_MARK, None)
                fallback.close()
        except Exception:
            pass
        try:
            super().close()
        except Exception:
            pass


# Псевдоним на уровне модуля: тесты могут подменять его как RotatingFileHandler.
RotatingFileHandler = _FallbackRotatingFileHandler


def log_dir():
    """Папка журналов: <data_dir()>/logs (config.data_dir учитывает APPDATA/XDG)."""
    return os.path.join(config.data_dir(), LOG_DIR_NAME)


def log_path():
    """Полный путь к файлу журнала."""
    return os.path.join(log_dir(), LOG_FILE_NAME)


def _parse_level(level):
    """Преобразовать уровень (int/str) в int; None, если не распознан."""
    if level is None or isinstance(level, bool):
        return None
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        text = level.strip().upper()
        if not text:
            return None
        if text.isdigit():
            return int(text)
        mapping = getattr(logging, 'getLevelNamesMapping', None)
        if callable(mapping):
            return mapping().get(text)
        return getattr(logging, '_nameToLevel', {}).get(text)  # pragma: no cover
    return None


def resolve_level(level=None):
    """Итоговый уровень: явный аргумент -> env DARKCARNIVAL_LOG_LEVEL -> DEBUG env -> INFO."""
    parsed = _parse_level(level)
    if parsed is not None:
        return parsed
    try:
        env_level = _parse_level(os.environ.get(ENV_LEVEL))
        if env_level is not None:
            return env_level
        debug = (os.environ.get(ENV_DEBUG) or '').strip().lower()
        if debug in _TRUE_VALUES:
            return logging.DEBUG
    except Exception:
        pass
    return logging.INFO


def _make_formatter():
    return logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)


def _make_stderr_handler(level=None):
    """Запасной обработчик: пишет в stderr, помечен как наш."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_make_formatter())
    if level is not None:
        handler.setLevel(level)
    setattr(handler, _HANDLER_MARK, True)
    setattr(handler, _STDERR_MARK, True)
    return handler


def _create_handler(level):
    """Файловый RotatingFileHandler или (при любой ошибке) stderr-обработчик.

    Никогда не выбрасывает исключений наружу.
    """
    try:
        directory = log_dir()
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, LOG_FILE_NAME)
        handler = RotatingFileHandler(
            path, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding='utf-8')
        handler.setFormatter(_make_formatter())
        handler.setLevel(level)
        setattr(handler, _HANDLER_MARK, True)
        return handler
    except Exception:
        return _make_stderr_handler(level)


def _managed_handlers(logger):
    try:
        return [h for h in list(logger.handlers) if getattr(h, _HANDLER_MARK, False)]
    except Exception:
        return []


def _detach(logger, handler):
    try:
        logger.removeHandler(handler)
    except Exception:
        pass
    try:
        handler.close()
    except Exception:
        pass


def setup_logging(level=None, force=False):
    """Настроить логирование пакета darkcarnival (idempotent, fail-silent).

    Первый вызов создаёт папку и файл журнала и вешает один обработчик на
    логгер 'darkcarnival' (дочерние логгеры наследуют его через propagate).
    Повторный вызов без force не добавляет обработчиков — только обновляет
    уровень. force=True пересоздаёт обработчик. При недоступности файла/папки
    используется StreamHandler(sys.stderr). Исключения наружу не выходят.
    """
    target = resolve_level(level)
    with _LOCK:
        pkg = logging.getLogger(LOGGER_NAME)
        root = logging.getLogger()
        try:
            # На корневом логгере наших обработчиков быть не должно — иначе
            # возможны дубли, если их туда добавили вручную/старой версией.
            for stale in _managed_handlers(root):
                _detach(root, stale)
            managed = _managed_handlers(pkg)
            if managed and not force:
                handler = managed[0]
                for extra in managed[1:]:
                    _detach(pkg, extra)
                try:
                    handler.setLevel(target)
                except Exception:
                    pass
                pkg.setLevel(target)
                pkg.propagate = False
                return pkg
            for old in managed:
                _detach(pkg, old)
            handler = _create_handler(target)
            pkg.addHandler(handler)
            pkg.setLevel(target)
            pkg.propagate = False
            return pkg
        except Exception:
            # Совсем крайний случай: не роняем запуск, по возможности ставим stderr.
            try:
                for old in _managed_handlers(pkg):
                    _detach(pkg, old)
                fallback = _make_stderr_handler(target)
                pkg.addHandler(fallback)
                pkg.setLevel(target)
                pkg.propagate = False
            except Exception:
                pass
            return pkg


def get_logger(name=LOGGER_NAME):
    """Стандартный логгер по имени (по умолчанию — логгер пакета)."""
    return logging.getLogger(name or LOGGER_NAME)
