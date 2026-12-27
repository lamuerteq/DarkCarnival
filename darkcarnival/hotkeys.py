"""Editable, input-only hotkeys. F8 is always an emergency release."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    key: str
    title: str
    default: str


ACTIONS = (
    Action('overlay', 'Показать / скрыть ESP', 'F5'),
    Action('heart', 'Только сердце / обратно', 'F6'),
    Action('bags', 'Только мешки 500 / обратно', 'F7'),
    Action('pause', 'Пауза и освобождение мыши', 'F8'),
    Action('record', 'Сохранить последние секунды', 'F9'),
    Action('diagnostics', 'Диагностический HUD', 'F10'),
    Action('settings', 'Открыть настройки', 'Insert'),
)
KEYS = {f'F{i}': 0x6f + i for i in range(1, 25)} | {
    'Insert': 0x2d, 'Home': 0x24, 'End': 0x23, 'Page Up': 0x21, 'Page Down': 0x22,
    **{k: ord(k) for k in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'},
    **{f'Num {i}': 0x60+i for i in range(10)},
}
MODIFIERS = {'Ctrl': 0x11, 'Alt': 0x12, 'Shift': 0x10}
DEFAULTS = {action.key: action.default for action in ACTIONS}


def parse(text):
    if not isinstance(text, str):
        return None
    if text.strip().casefold() in ('', 'off', 'выкл'):
        return 'Off', (), 0
    parts = text.split('+')
    all_names = {k.casefold(): k for k in KEYS | MODIFIERS}
    parts = [all_names.get(p.strip().casefold()) for p in parts]
    if not parts or parts[-1] not in KEYS or len(set(parts)) != len(parts):
        return None
    key, mods = parts[-1], parts[:-1]
    if any(m not in MODIFIERS for m in mods):
        return None
    ordered = tuple(m for m in MODIFIERS if m in mods)
    return '+'.join((*ordered, key)), tuple(MODIFIERS[m] for m in ordered), KEYS[key]


def validate(mapping):
    """Fail on ambiguous user choices. Keep F8 available even with modifiers."""
    used, out = {}, {}
    for action in ACTIONS:
        parsed = parse(mapping.get(action.key, action.default))
        if parsed is None:
            raise ValueError(f'{action.title}: введите клавишу, например Ctrl+F9, или Off')
        name, mods, vk = parsed
        if action.key == 'pause' and (not vk or mods):
            raise ValueError('Пауза: нужна одна клавиша без Ctrl, Alt или Shift')
        if vk == KEYS['F8'] and action.key != 'pause':
            raise ValueError('F8 зарезервирована для освобождения мыши')
        pause = parse(mapping.get('pause', 'F8'))
        if action.key != 'pause' and vk and pause and vk == pause[2]:
            raise ValueError(f'{action.title}: клавиша уже используется паузой')
        if vk and name in used:
            raise ValueError(f'{name}: конфликт «{used[name]}» и «{action.title}»')
        used[name], out[action.key] = action.title, name
    return out


def load(raw):
    try:
        return validate(raw if isinstance(raw, dict) else {})
    except ValueError:
        return dict(DEFAULTS)


def from_event(event):
    key = {'Prior': 'Page Up', 'Next': 'Page Down', **{f'KP_{i}': f'Num {i}' for i in range(10)}}.get(
        event.keysym, event.keysym)
    mods = [m for m, bit in (('Ctrl', 4), ('Alt', 0x20000), ('Shift', 1)) if event.state & bit]
    parsed = parse('+'.join((*mods, key)))
    return parsed[0] if parsed and parsed[2] else None


class Edges:
    def __init__(self, mapping):
        self.keys = {k: parse(v)[1:] for k, v in load(mapping).items()}
        self.down = set()

    def poll(self, pressed, active):
        # Sample while unfocused to avoid counting a held key on Alt+Tab.
        held = frozenset(vk for vk in MODIFIERS.values() if pressed(vk))
        now = set()
        for name, (mods, vk) in self.keys.items():
            if vk and pressed(vk) and (name == 'pause' or held == set(mods)):
                now.add(name)
        if self.keys['pause'][1] != KEYS['F8'] and pressed(KEYS['F8']):
            now.add('pause')
        out = now - self.down if active else set()
        self.down = now
        return out
