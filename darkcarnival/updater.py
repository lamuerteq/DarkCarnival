"""Проверка обновлений Dark Carnival по последнему релизу GitHub.

Модуль ничего не печатает и не выбрасывает исключений наружу: любая сетевая,
HTTP- или JSON-ошибка превращается в ``UpdateInfo.error``. Проверка при
запуске выполняется в фоновом daemon-потоке (:func:`start_check`), чтобы не
задерживать старт приложения.

Публичный API:
    UpdateInfo           — результат проверки (frozen dataclass)
    parse_version        — строка версии -> кортеж чисел
    is_newer             — сравнение версий (semver-подобное)
    check_latest         — синхронная проверка последнего релиза GitHub
    format_update_notice — готовая строка уведомления для консоли/UI
    UpdateCheckHandle    — фоновая проверка с потокобезопасными info/notice
    start_check          — создать и запустить фоновую проверку
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import __version__
from .logging_setup import get_logger

logger = get_logger(__name__)

DEFAULT_REPO = 'lamuerteq/DarkCarnival'
API_URL_TEMPLATE = 'https://api.github.com/repos/{repo}/releases/latest'
ENV_API_OVERRIDE = 'DC_UPDATE_API'

# Версия: необязательный префикс v, числовые компоненты через точку и
# необязательный суффикс (-rc1, +build.5, rc1 и т.п.), который отбрасывается.
_VERSION_RE = re.compile(
    r'^[vV]?\s*(\d+(?:\.\d+)*)(?:[-+_]?[0-9A-Za-z][0-9A-Za-z.+_-]*)?$')
_MAX_VERSION_LEN = 64


@dataclass(frozen=True)
class UpdateInfo:
    """Результат проверки обновлений."""

    current: str
    latest: str | None = None
    url: str | None = None
    available: bool = False
    error: str | None = None


def parse_version(text: str) -> tuple[int, ...]:
    """Разобрать версию в кортеж целых чисел.

    Понимает ``'v1.2.4'``, ``'1.2.4'``, ``' 1.2 '``, ``'1.2.4-rc1'``,
    ``'1.2.4+build'``. Для некорректных строк возвращает пустой кортеж.
    Суффиксы вроде ``-rc1`` отбрасываются (сравнивается числовая часть).
    """
    if not isinstance(text, str):
        return ()
    text = text.strip()
    if not text or len(text) > _MAX_VERSION_LEN:
        return ()
    match = _VERSION_RE.match(text)
    if not match:
        return ()
    try:
        return tuple(int(part) for part in match.group(1).split('.'))
    except ValueError:  # pragma: no cover - защита от гигантских чисел
        return ()


def is_newer(latest: str, current: str) -> bool:
    """Вернуть True, если версия ``latest`` новее ``current``.

    Сравнение идёт по числовым компонентам: ``1.10.0 > 1.9.9``,
    ``1.2`` и ``1.2.0`` считаются равными, префикс ``v`` игнорируется.
    Если хотя бы одна версия не разбирается — False.
    """
    new = parse_version(latest)
    old = parse_version(current)
    if not new or not old:
        return False
    width = max(len(new), len(old))
    new = new + (0,) * (width - len(new))
    old = old + (0,) * (width - len(old))
    return new > old


def _api_url(repo: str = DEFAULT_REPO) -> str:
    override = (os.environ.get(ENV_API_OVERRIDE) or '').strip()
    if override:
        return override
    name = str(repo or DEFAULT_REPO).strip().strip('/')
    return API_URL_TEMPLATE.format(repo=name)


def _short_exception(exc: BaseException, limit: int = 100) -> str:
    text = ' '.join(str(exc).split())
    if len(text) > limit:
        text = text[:limit - 3].rstrip() + '...'
    return text


def _friendly_error(exc: BaseException) -> str:
    """Короткое человекочитаемое описание ошибки (без трейсбеков)."""
    if isinstance(exc, HTTPError):
        code = getattr(exc, 'code', None)
        if code == 403:
            return 'GitHub ограничил частоту запросов (HTTP 403)'
        if code == 404:
            return 'релиз не найден на GitHub (HTTP 404)'
        if code:
            return f'GitHub ответил ошибкой HTTP {code}'
        return 'GitHub вернул ошибку HTTP'
    if isinstance(exc, URLError):
        reason = getattr(exc, 'reason', None)
        reason_text = str(reason).lower()
        if (isinstance(reason, TimeoutError)
                or 'timed out' in reason_text or 'timeout' in reason_text):
            return 'таймаут проверки обновлений'
        return 'нет связи с GitHub'
    if isinstance(exc, TimeoutError):
        return 'таймаут проверки обновлений'
    if isinstance(exc, (json.JSONDecodeError, UnicodeError)):
        return 'некорректный ответ GitHub'
    if isinstance(exc, OSError):
        detail = _short_exception(exc)
        return f'ошибка сети: {detail}' if detail else 'ошибка сети'
    detail = _short_exception(exc)
    if detail:
        return f'ошибка проверки обновлений: {detail}'
    return 'ошибка проверки обновлений'


def _info_from_payload(payload: object, current: str) -> UpdateInfo:
    if not isinstance(payload, dict):
        return UpdateInfo(current=current, error='некорректный ответ GitHub')

    tag = payload.get('tag_name')
    if not isinstance(tag, str) or not tag.strip():
        return UpdateInfo(current=current,
                          error='в ответе GitHub нет версии релиза')
    tag = tag.strip()

    url = payload.get('html_url')
    if not isinstance(url, str) or not url.strip():
        return UpdateInfo(current=current, latest=tag,
                          error='в ответе GitHub нет ссылки на релиз')
    url = url.strip()

    if not parse_version(tag):
        return UpdateInfo(current=current, latest=tag, url=url,
                          error='не удалось разобрать версию релиза')

    return UpdateInfo(
        current=current,
        latest=tag,
        url=url,
        available=is_newer(tag, current),
    )


def check_latest(current: str | None = None, timeout: float = 1.5,
                 repo: str = DEFAULT_REPO) -> UpdateInfo:
    """Проверить последний релиз GitHub и сравнить с ``current``.

    ``current`` по умолчанию берётся из ``darkcarnival.__version__``.
    Адрес API можно переопределить переменной окружения ``DC_UPDATE_API``.
    Функция синхронная, ничего не печатает и никогда не бросает исключений:
    при любой ошибке возвращает ``UpdateInfo(current=..., error=...)`` с
    ``available=False``.
    """
    if current is None:
        current = __version__
    else:
        current = str(current)

    try:
        request = Request(
            _api_url(repo),
            headers={
                'User-Agent': f'DarkCarnival/{current}',
                'Accept': 'application/vnd.github+json',
            },
        )
        try:
            response = urlopen(request, timeout=timeout)
        except HTTPError as exc:
            try:
                exc.close()
            except Exception:  # noqa: BLE001 - закрытие best-effort
                pass
            raise
        try:
            raw = response.read()
        finally:
            close = getattr(response, 'close', None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - закрытие best-effort
                    pass

        if isinstance(raw, bytes):
            text = raw.decode('utf-8', errors='replace')
        elif isinstance(raw, str):
            text = raw
        else:
            return UpdateInfo(current=current,
                              error='некорректный ответ GitHub')

        payload = json.loads(text)
        return _info_from_payload(payload, current)
    except Exception as exc:  # noqa: BLE001 - проверка обновлений fail-silent
        return UpdateInfo(current=current, error=_friendly_error(exc))


def _with_v_prefix(version: str) -> str:
    text = (version or '').strip()
    if not text:
        return ''
    return text if text[0] in 'vV' else 'v' + text


def format_update_notice(info: UpdateInfo | None) -> str | None:
    """Строка уведомления об обновлении или None, если его нет/ошибка."""
    if info is None or not info.available or info.error:
        return None
    latest = _with_v_prefix(info.latest or '')
    url = (info.url or '').strip().replace('\r', '').replace('\n', '')
    if not latest or not url:
        return None
    current = _with_v_prefix(info.current or '') or '?'
    return f'Доступно обновление: {latest} (у вас {current}) — {url}'


class UpdateCheckHandle:
    """Фоновая проверка обновлений в daemon-потоке.

    Создание сразу запускает поток и не блокирует вызывающего. ``info``
    остаётся ``None``, пока проверка не завершится; ``notice()`` возвращает
    ``None`` до готовности или если обновление не требуется. Методы
    потокобезопасны; исключения потока превращаются в ``UpdateInfo.error``.
    """

    def __init__(self, current: str | None = None, timeout: float = 1.5,
                 repo: str = DEFAULT_REPO):
        self._current = __version__ if current is None else str(current)
        self._timeout = timeout
        self._repo = repo
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._info: UpdateInfo | None = None
        self._thread = threading.Thread(
            target=self._run,
            name='DarkCarnival-update-check',
            daemon=True,
        )
        self._started = False
        try:
            self._thread.start()
            self._started = True
        except Exception as exc:  # noqa: BLE001 - не роняем запуск приложения
            self._info = UpdateInfo(current=self._current,
                                    error=_friendly_error(exc))
            self._done.set()

    def _run(self) -> None:
        try:
            info = check_latest(current=self._current, timeout=self._timeout,
                                repo=self._repo)
            if not isinstance(info, UpdateInfo):
                info = UpdateInfo(current=self._current,
                                  error='внутренняя ошибка проверки обновлений')
        except Exception as exc:  # noqa: BLE001 - поток не должен падать
            try:
                logger.warning('update check thread failed: %s', exc)
            except Exception:
                pass
            info = UpdateInfo(current=self._current,
                              error=_friendly_error(exc))
        with self._lock:
            self._info = info
        self._done.set()

    @property
    def info(self) -> UpdateInfo | None:
        """Результат проверки или None, пока она не завершена."""
        with self._lock:
            return self._info

    @property
    def done(self) -> bool:
        """True, когда фоновая проверка завершилась (успешно или с ошибкой)."""
        return self._done.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """Дождаться завершения проверки (без исключений)."""
        return self._done.wait(timeout)

    def notice(self) -> str | None:
        """Готовая строка уведомления или None, если обновления нет/ошибка."""
        info = self.info
        if info is None:
            return None
        return format_update_notice(info)

    def join(self, timeout: float | None = None) -> bool:
        """Присоединиться к фоновому потоку; True — проверка завершена."""
        if self._started:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True


def start_check(current: str | None = None, timeout: float = 1.5,
                repo: str = DEFAULT_REPO) -> UpdateCheckHandle:
    """Запустить фоновую проверку обновлений и сразу вернуть handle."""
    return UpdateCheckHandle(current=current, timeout=timeout, repo=repo)
