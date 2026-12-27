"""Оформление консоли: шапка с меню, цветной журнал, короткие строки состояния.

Цвета — через colorama (если её нет, печатаем без цвета). Символы — только из
набора, который есть в шрифтах консоли Windows (рамки, ● ♦ ► ♥ ■ □); если
кодировка вывода их не умеет, заменяем на ASCII.
"""
from __future__ import annotations

import os
import re
import sys

try:
    import colorama
    if hasattr(colorama, 'just_fix_windows_console'):
        colorama.just_fix_windows_console()
    else:
        colorama.init()
    from colorama import Fore, Style
    GOLD = Fore.YELLOW + Style.BRIGHT
    PURPLE = Fore.MAGENTA + Style.BRIGHT
    PURPLE_DIM = Fore.MAGENTA
    CYAN = Fore.CYAN + Style.BRIGHT
    GREEN = Fore.GREEN + Style.BRIGHT
    RED = Fore.RED + Style.BRIGHT
    WHITE = Fore.WHITE + Style.BRIGHT
    DIM = Style.DIM
    RESET = Style.RESET_ALL
except Exception:                       # colorama нет — без цвета
    GOLD = PURPLE = PURPLE_DIM = CYAN = GREEN = RED = WHITE = DIM = RESET = ''

_ANSI = re.compile(r'\x1b\[[0-9;]*m')
_FALLBACK = {'╔': '+', '╗': '+', '╚': '+', '╝': '+', '═': '=', '║': '|', '─': '-', '●': '*', '♦': '*',
             '►': '>', '♥': '<3', '■': '#', '□': 'o', '·': '-', '—': '-', '…': '...', '«': '"', '»': '"',
             '×': 'x', '~': '~'}

BOX_W = 58          # ширина рамки шапки (видимых символов внутри)


def _encoding():
    return getattr(sys.stdout, 'encoding', None) or 'utf-8'


def safe(text: str) -> str:
    """Вернуть text, заменив символы, которые не печатаются в текущей кодировке."""
    enc = _encoding()
    try:
        text.encode(enc)
        return text
    except (UnicodeEncodeError, LookupError):
        pass
    out = []
    for ch in text:
        try:
            ch.encode(enc)
            out.append(ch)
        except (UnicodeEncodeError, LookupError):
            out.append(_FALLBACK.get(ch, '?'))
    return ''.join(out)


def visible_len(text: str) -> int:
    return len(_ANSI.sub('', text))


def print_line(text: str = ''):
    """Status and diagnostic output must not interrupt tracking."""
    if sys.stdout is not None:
        print(safe(text), flush=True)


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def _box_line(content: str, width: int = BOX_W) -> str:
    pad = max(0, width - visible_len(content))
    return f'  {PURPLE}║{RESET}{content}{" " * pad}{PURPLE}║{RESET}'


def print_banner(version: str, lines: list[str], options: list[tuple[str, str]]) -> None:
    """Очистить экран и напечатать шапку, строки состояния и нумерованное меню.

    lines — уже готовые строки (могут содержать цвета colorama);
    options — [('1', 'Живой режим …'), …, ('0', 'Выход')]."""
    clear_screen()
    w = BOX_W
    print_line(f'  {PURPLE}╔{"═" * w}╗{RESET}')
    title = f'  {GOLD}♦  D A R K   C A R N I V A L  ♦{RESET}'
    print_line(_box_line(title, w))
    sub = f'  {WHITE}трекер мини-игры «Игра в ящики»{RESET}  {DIM}v{version}{RESET}'
    print_line(_box_line(sub, w))
    print_line(f'  {PURPLE}╚{"═" * w}╝{RESET}')
    print_line()
    for ln in lines or []:
        print_line(f'  {PURPLE_DIM}●{RESET} {ln}')
    if lines:
        print_line()
    for key, text in options or []:
        k = str(key)
        col = DIM if k == '0' else ''
        print_line(f'   {GOLD}[{k}]{RESET}  {col}{text}{RESET}')
    print_line()
    print_line(f'  {PURPLE_DIM}{"─" * (w + 2)}{RESET}')


def _log_style(text: str):
    low = text.lower()
    if 'ошибк' in low or 'внимание' in low or 'не удалось' in low or 'недоступн' in low:
        return RED, '!'
    if 'мышь заблокирована' in low:
        return PURPLE, '■'
    if 'мышь разблокирована' in low:
        return GREEN, '□'
    if low.startswith('старт') or 'игра идёт' in low:
        return GOLD, '►'
    if 'мини-игра найдена' in low or 'ожидание мини-игры' in low:
        return PURPLE, '●'
    if 'готово' in low:
        return GREEN, '♥'
    if 'игра закончилась' in low or low.startswith('конец'):
        return GOLD, '■'
    if 'волна' in low:
        return CYAN, '~'
    if 'пауза' in low:
        return GOLD, '‖' if _can('‖') else '|'
    if 'новая игра' in low or 'открыт ящик' in low:
        return GOLD, '►'
    if text.startswith('→'):
        return WHITE, '►'
    return '', '·'


def _can(ch):
    try:
        ch.encode(_encoding())
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def log_line(t: float, text: str) -> str:
    """Одна строка журнала: '  [  12.34s] ~ волна 3: …' с подсветкой по смыслу."""
    col, mark = _log_style(text)
    if text.startswith('→'):
        text = text[1:].lstrip()
    return safe(f'  {DIM}[{t:7.2f}s]{RESET} {col}{mark} {text}{RESET}')


_STAGES = {
    'idle': (DIM, '●', 'ожидание мини-игры'),
    'armed': (PURPLE, '♦', 'мини-игра найдена — жду начала'),
    'game': (GREEN, '►', 'игра началась'),
    'done': (GOLD, '■', 'игра закончилась'),
}


def stage_line(stage: str, detail: str = '') -> str:
    """Короткая строка смены состояния фонового режима, например '● ожидание мини-игры'."""
    col, mark, name = _STAGES.get(stage, ('', '●', str(stage)))
    tail = f'  {DIM}{detail}{RESET}' if detail else ''
    return safe(f'  {col}{mark} {name}{RESET}{tail}')


def update_line(notice: str) -> str:
    """Жёлтая строка уведомления об обновлении (пустой текст -> '')."""
    text = str(notice or '').strip()
    if not text:
        return ''
    return f'{GOLD}{text}{RESET}'


if __name__ == '__main__':      # быстрый просмотр: python -m darkcarnival.console
    print_banner('1.3.1', [f'Окно Dota 2: {GREEN}найдено 1920x1080{RESET}   ·   захват: mss   ·   калибровка: эталон 16:9'],
                 [('1', 'Живой режим — схема 4×6'), ('2', 'Проверить на записи'), ('0', 'Выход')])
    for t, s in [(1.0, '→ запоминаю лут'), (2.0, 'мышь заблокирована; F8 — разблокировать'),
                 (5.5, 'волна 3: 10 пар'), (9.1, 'ГОТОВО — выбирай'), (9.2, 'мышь разблокирована: готово'),
                 (12.0, 'ВНИМАНИЕ: движение после паузы'), (13.0, 'открыт ящик #7 (сердце)')]:
        print(log_line(t, s))
    for st in ('idle', 'armed', 'game', 'done'):
        print(stage_line(st, 'фон'))
