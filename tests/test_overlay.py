"""Тесты ESP-оверлея: чистые помощники, отрисовка на фейковом Canvas и Tk."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from darkcarnival import overlay
from darkcarnival.overlay import (
    BIG_COLOR,
    CONF_GOLD,
    CONF_GREEN,
    CONF_RED,
    CONF_TRACK,
    CRATE_COLOR,
    HEART_COLOR,
    KEY,
    OPENED_COLOR,
    OverlayWindow,
    WS_EX_LAYERED,
    WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW,
    WS_EX_TRANSPARENT,
    _ex_style_flags,
    conf_color,
    conf_text,
    draw_markers,
    marker_specs,
)

HEART = 'heart'
BIG = 'big'
OTHER = 'other'
UNKNOWN = 'unknown'
N = 24


def make_res(**kw):
    """Фейковый Result, совместимый с ui.view(res)."""
    base = dict(
        phase='settled',
        labels=[UNKNOWN] * N,
        preview=[UNKNOWN] * N,
        picks=[],
        opened=set(),
        conf=[1.0] * N,
        has_answer=False,
        paused=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def make_state(points, sides=None, count=None):
    """Фейковый TrackerState (duck typing)."""
    pts = dict(points)
    return SimpleNamespace(
        points=pts,
        sides=dict(sides or {}),
        count=len(pts) if count is None else count,
        homography=None,
    )


class FakeCanvas:
    """Минимальная запись вызовов tk.Canvas."""

    def __init__(self):
        self.items = []
        self.clears = 0
        self.config = {}

    def configure(self, **kw):
        self.config.update(kw)

    def delete(self, *args):
        self.items = []
        self.clears += 1

    def create_rectangle(self, *args, **kw):
        self.items.append(('rectangle', args, kw))

    def create_text(self, *args, **kw):
        self.items.append(('text', args, kw))

    def create_oval(self, *args, **kw):
        self.items.append(('oval', args, kw))

    def create_line(self, *args, **kw):
        self.items.append(('line', args, kw))

    def of(self, kind):
        return [(a, kw) for k, a, kw in self.items if k == kind]

    def texts(self):
        return [kw.get('text') for k, a, kw in self.items if k == 'text']

    def colors(self):
        out = []
        for _k, _a, kw in self.items:
            for field in ('outline', 'fill'):
                v = kw.get(field)
                if v:
                    out.append(str(v).lower())
        return out


class FakeWin:
    """Минимальный stand-in Tk-окна для show/hide/place_region без Tk."""

    def __init__(self):
        self.attrs = {}
        self.lifted = 0
        self.withdrawn = 0
        self.deiconified = 0
        self.geometry_value = None
        self.destroyed = False

    def deiconify(self):
        self.deiconified += 1

    def update_idletasks(self):
        pass

    def withdraw(self):
        self.withdrawn += 1

    def attributes(self, *args):
        if len(args) >= 2:
            self.attrs[args[0]] = args[1]
            return None
        return self.attrs.get(args[0]) if args else None

    def lift(self):
        self.lifted += 1

    def geometry(self, value=None):
        self.geometry_value = value
        return value

    def destroy(self):
        self.destroyed = True


def bare_overlay():
    """OverlayWindow без Tk: только то, что нужно render()."""
    ov = OverlayWindow.__new__(OverlayWindow)
    ov.cv = FakeCanvas()
    ov.win = None
    ov.hwnd = None
    ov._region = None
    ov._visible = False
    ov._destroyed = False
    ov._topmost_at = 0.0
    return ov


def by_slot(specs):
    return {s['slot']: s for s in specs}


class MarkerSpecsTests(unittest.TestCase):
    def test_empty_tracker_or_zero_count_yields_nothing(self):
        res = make_res(phase='shuffle')
        self.assertEqual(marker_specs(res, None), [])
        self.assertEqual(marker_specs(res, make_state({})), [])
        self.assertEqual(marker_specs(res, make_state({}, count=0)), [])
        self.assertEqual(marker_specs(res, make_state({1: (50, 60)}, count=0)), [])
        self.assertEqual(marker_specs(None, make_state({1: (50, 60)})), [])

    def test_shuffle_without_answer_shows_heart_big_and_subtle_crates(self):
        labels = [UNKNOWN] * N
        labels[2] = HEART
        labels[7] = BIG
        labels[9] = OTHER
        labels[11] = UNKNOWN
        res = make_res(
            phase='shuffle', labels=labels, has_answer=False, picks=[2, 7],
            conf=[1.0] * N,
        )
        state = make_state({
            2: (100, 200), 7: (300.5, 400.25), 9: (500, 500), 11: (700, 600),
        }, sides={2: 40})
        specs = marker_specs(res, state)
        self.assertEqual([s['slot'] for s in specs], [2, 7, 9, 11])
        m = by_slot(specs)

        # сердце видно уже во время shuffle, хотя has_answer=False
        s2 = m[2]
        self.assertEqual((s2['x'], s2['y']), (100.0, 200.0))
        self.assertAlmostEqual(s2['half'], max(12, 0.85 * 40))
        self.assertEqual(s2['color'], HEART_COLOR)
        self.assertEqual(s2['width'], 3)
        self.assertEqual(s2['text'], '♥')
        self.assertEqual(s2['kind'], 'heart')
        self.assertEqual(s2['icon'], 'heart')
        self.assertIsNone(s2['pick'])          # picks без has_answer игнорируются
        self.assertFalse(s2['low_conf'])
        self.assertFalse(s2['opened'])
        self.assertEqual(s2['conf'], 1.0)
        self.assertEqual(set(s2), {'slot', 'x', 'y', 'half', 'color', 'width',
                                   'text', 'pick', 'low_conf', 'opened', 'kind',
                                   'icon', 'conf'})

        # большой мешок «500» тоже виден во время shuffle
        s7 = m[7]
        self.assertEqual((s7['x'], s7['y']), (300.5, 400.25))
        self.assertAlmostEqual(s7['half'], max(12, 0.85 * 30))   # сторона по умолчанию 30
        self.assertEqual(s7['color'], BIG_COLOR)
        self.assertEqual(s7['width'], 3)
        self.assertEqual(s7['text'], '500')
        self.assertEqual(s7['kind'], 'big')
        self.assertEqual(s7['icon'], 'bag')
        self.assertIsNone(s7['pick'])
        self.assertFalse(s7['low_conf'])
        self.assertFalse(s7['opened'])
        self.assertEqual(s7['conf'], 1.0)

        # OTHER / UNKNOWN — только тонкий фиолетовый контур без текста
        for slot in (9, 11):
            s = m[slot]
            self.assertEqual(s['kind'], 'crate')
            self.assertEqual(s['icon'], 'crate')
            self.assertEqual(s['color'], CRATE_COLOR)
            self.assertEqual(s['width'], 2)
            self.assertEqual(s['text'], '')
            self.assertIsNone(s['pick'])
            self.assertFalse(s['low_conf'])
            self.assertFalse(s['opened'])
            self.assertEqual(s['conf'], 1.0)

    def test_shuffle_low_conf_strict_and_opened_ignored_before_answer(self):
        labels = [UNKNOWN] * N
        labels[0] = HEART
        labels[1] = BIG
        labels[2] = HEART
        labels[3] = BIG
        conf = [1.0] * N
        conf[0] = 0.59          # ниже порога — «?»
        conf[1] = 0.60          # ровно порог — не низкая
        conf[2] = 0.0
        conf[3] = 0.59
        res = make_res(
            phase='shuffle', labels=labels, has_answer=False, picks=[],
            opened={2, 3}, conf=conf,
        )
        state = make_state({0: (10, 10), 1: (20, 20), 2: (30, 30), 3: (40, 40)})
        m = by_slot(marker_specs(res, state))
        self.assertEqual(m[0]['kind'], 'heart')
        self.assertEqual(m[0]['icon'], 'heart')
        self.assertTrue(m[0]['low_conf'])
        self.assertAlmostEqual(m[0]['conf'], 0.59)
        self.assertEqual(m[1]['kind'], 'big')
        self.assertFalse(m[1]['low_conf'])
        self.assertAlmostEqual(m[1]['conf'], 0.60)
        # opened не применяется в shuffle без ответа (и в opening без ответа — тоже)
        self.assertEqual(m[2]['kind'], 'heart')
        self.assertTrue(m[2]['low_conf'])
        self.assertFalse(m[2]['opened'])
        self.assertEqual(m[2]['conf'], 0.0)
        self.assertEqual(m[3]['kind'], 'big')
        self.assertTrue(m[3]['low_conf'])
        self.assertFalse(m[3]['opened'])
        self.assertAlmostEqual(m[3]['conf'], 0.59)

        # нет списка conf — не падаем, не помечаем «?», conf по умолчанию 1.0
        res_noconf = make_res(
            phase='shuffle', labels=labels, has_answer=False, conf=None,
        )
        m2 = by_slot(marker_specs(res_noconf, state))
        self.assertFalse(any(s['low_conf'] for s in m2.values()))
        self.assertTrue(all(s['conf'] == 1.0 for s in m2.values()))

        # битые значения conf не роняют и трактуются как 1.0
        bad = [None, 'oops', float('nan'), float('inf')] + [1.0] * (N - 4)
        res_bad = make_res(phase='shuffle', labels=labels, has_answer=False, conf=bad)
        m3 = by_slot(marker_specs(res_bad, state))
        for slot in (0, 1, 2, 3):
            self.assertEqual(m3[slot]['conf'], 1.0)
            self.assertFalse(m3[slot]['low_conf'])

        # значения вне 0..1 зажимаются
        clamp = [1.0] * N
        clamp[0] = 5.0
        clamp[1] = -1.0
        res_clamp = make_res(phase='shuffle', labels=labels, has_answer=False, conf=clamp)
        mc = by_slot(marker_specs(res_clamp, state))
        self.assertEqual(mc[0]['conf'], 1.0)
        self.assertFalse(mc[0]['low_conf'])
        self.assertEqual(mc[1]['conf'], 0.0)
        self.assertTrue(mc[1]['low_conf'])

    def test_shuffle_camera_movement_follows_tracker_points(self):
        labels = [UNKNOWN] * N
        labels[0] = HEART
        labels[1] = BIG
        res = make_res(phase='shuffle', labels=labels, has_answer=False)
        a = by_slot(marker_specs(res, make_state({0: (100, 200), 1: (300, 400)})))
        b = by_slot(marker_specs(res, make_state({0: (180.5, 240.25), 1: (340, 410)})))
        self.assertEqual((a[0]['x'], a[0]['y']), (100.0, 200.0))
        self.assertEqual((b[0]['x'], b[0]['y']), (180.5, 240.25))
        self.assertEqual((a[1]['x'], a[1]['y']), (300.0, 400.0))
        self.assertEqual((b[1]['x'], b[1]['y']), (340.0, 410.0))
        for key in ('slot', 'half', 'color', 'width', 'text', 'pick',
                    'low_conf', 'opened', 'kind', 'icon', 'conf'):
            self.assertEqual(a[0][key], b[0][key], key)
            self.assertEqual(a[1][key], b[1][key], key)
        self.assertEqual((a[0]['kind'], a[1]['kind']), ('heart', 'big'))

    def test_idle_shows_previous_answer_only_with_has_answer(self):
        labels = [UNKNOWN] * N
        labels[0] = HEART
        labels[1] = BIG
        labels[2] = OTHER
        state = make_state({0: (10, 10), 1: (20, 20), 2: (30, 30)})
        res_idle = make_res(
            phase='idle', labels=labels, has_answer=True, picks=[0],
            conf=[1.0] * N,
        )
        m = by_slot(marker_specs(res_idle, state))
        self.assertEqual((m[0]['kind'], m[0]['icon'], m[0]['pick']), ('heart', 'heart', 1))
        self.assertEqual((m[1]['kind'], m[1]['icon'], m[1]['text']), ('big', 'bag', '500'))
        self.assertEqual((m[2]['kind'], m[2]['icon'], m[2]['text']), ('crate', 'crate', ''))

        res_idle_no_answer = make_res(
            phase='idle', labels=labels, has_answer=False, picks=[0],
        )
        m2 = by_slot(marker_specs(res_idle_no_answer, state))
        for slot in (0, 1, 2):
            self.assertEqual(m2[slot]['kind'], 'crate')
            self.assertEqual(m2[slot]['text'], '')
            self.assertEqual(m2[slot]['icon'], 'crate')
            self.assertIsNone(m2[slot]['pick'])

    def test_opening_dims_opened_crates_and_keeps_other_contents(self):
        labels = [UNKNOWN] * N
        labels[0] = HEART
        labels[2] = BIG
        labels[4] = HEART
        res = make_res(
            phase='opening', labels=labels, has_answer=True, picks=[0, 4],
            opened={2}, conf=[1.0] * N,
        )
        state = make_state({0: (50, 60), 2: (150, 160), 4: (250, 260)})
        m = by_slot(marker_specs(res, state))
        self.assertEqual((m[0]['kind'], m[0]['icon'], m[0]['pick']), ('heart', 'heart', 1))
        self.assertEqual((m[2]['kind'], m[2]['icon']), ('opened', 'opened'))
        self.assertEqual(m[2]['color'], OPENED_COLOR)
        self.assertEqual(m[2]['width'], 2)
        self.assertEqual(m[2]['text'], '')
        self.assertTrue(m[2]['opened'])
        self.assertIsNone(m[2]['pick'])
        self.assertFalse(m[2]['low_conf'])
        self.assertEqual(m[2]['conf'], 1.0)   # у открытого ящика conf не показывается
        self.assertEqual((m[4]['kind'], m[4]['icon'], m[4]['pick']), ('heart', 'heart', 2))

    def test_small_side_clamped_to_minimum_half(self):
        res = make_res(phase='drop')
        state = make_state({0: (10, 10)}, sides={0: 5})
        (s,) = marker_specs(res, state)
        self.assertEqual(s['half'], 12)

    def test_answer_heart_big_pick_opened_low_conf_and_omitted(self):
        labels = [UNKNOWN] * N
        labels[0] = HEART
        labels[2] = BIG
        labels[4] = HEART
        labels[6] = BIG
        labels[8] = BIG
        labels[9] = OTHER
        labels[10] = HEART       # не отслеживается — нет в points
        labels[11] = BIG         # не отслеживается
        conf = [1.0] * N
        conf[4] = 0.45           # низкая уверенность у выбранного сердца
        conf[6] = 0.60           # ровно порог — не низкая
        conf[8] = 0.59           # низкая у большого мешка
        res = make_res(
            phase='settled', labels=labels, picks=[0, 2, 4], opened={2},
            conf=conf, has_answer=True,
        )
        state = make_state({
            0: (50, 60), 2: (150, 160), 4: (250, 260),
            6: (350, 360), 8: (450, 460), 9: (550, 560),
        })
        specs = marker_specs(res, state)
        self.assertEqual([s['slot'] for s in specs], [0, 2, 4, 6, 8, 9])
        m = by_slot(specs)

        # сердце, выбран первым
        self.assertEqual(m[0]['kind'], 'heart')
        self.assertEqual(m[0]['icon'], 'heart')
        self.assertEqual(m[0]['color'], HEART_COLOR)
        self.assertEqual(m[0]['width'], 3)
        self.assertEqual(m[0]['text'], '♥')
        self.assertEqual(m[0]['pick'], 1)
        self.assertFalse(m[0]['low_conf'])
        self.assertFalse(m[0]['opened'])
        self.assertEqual(m[0]['conf'], 1.0)

        # открытый ящик: приглушён, без номера выбора
        self.assertEqual(m[2]['kind'], 'opened')
        self.assertEqual(m[2]['icon'], 'opened')
        self.assertEqual(m[2]['color'], OPENED_COLOR)
        self.assertTrue(m[2]['opened'])
        self.assertIsNone(m[2]['pick'])
        self.assertEqual(m[2]['text'], '')
        self.assertEqual(m[2]['width'], 2)
        self.assertEqual(m[2]['conf'], 1.0)

        # сердце: номер 3 (индекс в res.picks + 1), низкая уверенность
        self.assertEqual(m[4]['kind'], 'heart')
        self.assertEqual(m[4]['icon'], 'heart')
        self.assertEqual(m[4]['text'], '♥')
        self.assertEqual(m[4]['pick'], 3)
        self.assertTrue(m[4]['low_conf'])
        self.assertAlmostEqual(m[4]['conf'], 0.45)

        # большой мешок: 500, выбора нет, 0.60 — не низкая уверенность
        self.assertEqual(m[6]['kind'], 'big')
        self.assertEqual(m[6]['icon'], 'bag')
        self.assertEqual(m[6]['color'], BIG_COLOR)
        self.assertEqual(m[6]['width'], 3)
        self.assertEqual(m[6]['text'], '500')
        self.assertIsNone(m[6]['pick'])
        self.assertFalse(m[6]['low_conf'])
        self.assertAlmostEqual(m[6]['conf'], 0.60)

        # большой мешок: 0.59 — низкая уверенность, без выбора
        self.assertEqual(m[8]['kind'], 'big')
        self.assertEqual(m[8]['icon'], 'bag')
        self.assertEqual(m[8]['text'], '500')
        self.assertIsNone(m[8]['pick'])
        self.assertTrue(m[8]['low_conf'])
        self.assertAlmostEqual(m[8]['conf'], 0.59)

        # обычный ящик без ценной метки
        self.assertEqual(m[9]['kind'], 'crate')
        self.assertEqual(m[9]['icon'], 'crate')
        self.assertEqual(m[9]['color'], CRATE_COLOR)
        self.assertEqual(m[9]['text'], '')
        self.assertIsNone(m[9]['pick'])
        self.assertFalse(m[9]['low_conf'])
        self.assertEqual(m[9]['conf'], 1.0)

        # слоты 10 и 11 не в points — их нет в спеках
        self.assertNotIn(10, m)
        self.assertNotIn(11, m)

    def test_pick_numbers_follow_res_picks_order(self):
        labels = [UNKNOWN] * N
        labels[1] = BIG
        labels[3] = BIG
        labels[5] = HEART
        res = make_res(labels=labels, picks=[5, 3, 1], has_answer=True)
        state = make_state({1: (10, 10), 3: (30, 30), 5: (50, 50)})
        m = by_slot(marker_specs(res, state))
        self.assertEqual(m[5]['pick'], 1)
        self.assertEqual(m[3]['pick'], 2)
        self.assertEqual(m[1]['pick'], 3)
        self.assertEqual((m[5]['kind'], m[3]['kind'], m[1]['kind']),
                         ('heart', 'big', 'big'))

    def test_reveal_uses_preview_labels_only(self):
        preview = [UNKNOWN] * N
        preview[1] = HEART
        preview[2] = OTHER
        preview[3] = BIG
        labels = [UNKNOWN] * N
        labels[0] = HEART
        conf = [1.0] * N
        conf[3] = 0.1
        res = make_res(
            phase='reveal', preview=preview, labels=labels, picks=[0],
            opened={3}, conf=conf, has_answer=True,
        )
        state = make_state({0: (10, 10), 1: (20, 20), 2: (30, 30), 3: (40, 40)})
        m = by_slot(marker_specs(res, state))
        self.assertEqual(set(m), {0, 1, 2, 3})

        # в reveal нет ответа: слот 0 — обычный ящик, не сердце
        self.assertEqual(m[0]['kind'], 'crate')
        self.assertEqual(m[0]['icon'], 'crate')
        self.assertEqual(m[0]['color'], CRATE_COLOR)
        self.assertEqual(m[0]['text'], '')
        self.assertIsNone(m[0]['pick'])

        self.assertEqual(m[1]['kind'], 'heart')
        self.assertEqual(m[1]['icon'], 'heart')
        self.assertEqual(m[1]['color'], HEART_COLOR)
        self.assertEqual(m[1]['text'], '♥')
        self.assertEqual(m[1]['width'], 3)

        self.assertEqual(m[2]['kind'], 'crate')
        self.assertEqual(m[2]['icon'], 'crate')

        # предпросмотр большого мешка; opened/low_conf/conf в reveal не действуют
        self.assertEqual(m[3]['kind'], 'big')
        self.assertEqual(m[3]['icon'], 'bag')
        self.assertEqual(m[3]['color'], BIG_COLOR)
        self.assertEqual(m[3]['text'], '500')
        self.assertFalse(m[3]['opened'])
        self.assertFalse(m[3]['low_conf'])
        self.assertEqual(m[3]['conf'], 1.0)
        self.assertEqual(m[1]['conf'], 1.0)
        self.assertIsNone(m[3]['pick'])

    def test_camera_movement_moves_specs(self):
        labels = [UNKNOWN] * N
        labels[0] = HEART
        res = make_res(labels=labels, picks=[0], has_answer=True)
        a = marker_specs(res, make_state({0: (100, 200)}))
        b = marker_specs(res, make_state({0: (180.5, 240.25)}))
        self.assertEqual((a[0]['x'], a[0]['y']), (100.0, 200.0))
        self.assertEqual((b[0]['x'], b[0]['y']), (180.5, 240.25))
        # всё остальное совпадает
        for key in ('slot', 'half', 'color', 'width', 'text', 'pick', 'low_conf', 'opened',
                    'kind', 'icon', 'conf'):
            self.assertEqual(a[0][key], b[0][key], key)


class StyleFlagsTests(unittest.TestCase):
    def test_ex_style_flags_combine_click_through_bits(self):
        flags = _ex_style_flags()
        for bit in (WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW):
            self.assertTrue(flags & bit, hex(bit))
        self.assertEqual(
            flags,
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        )
        # база сохраняется
        self.assertEqual(_ex_style_flags(0x100), flags | 0x100)
        # помощник доступен и через класс
        self.assertEqual(OverlayWindow._ex_style_flags(), flags)


class DrawMarkersTests(unittest.TestCase):
    def _answer_specs(self):
        labels = [UNKNOWN] * N
        labels[0] = HEART
        labels[2] = BIG
        labels[4] = HEART
        labels[6] = BIG
        labels[8] = BIG
        conf = [1.0] * N
        conf[4] = 0.45
        conf[8] = 0.59
        res = make_res(labels=labels, picks=[0, 2, 4, 6], opened={2}, conf=conf, has_answer=True)
        state = make_state({
            0: (50, 60), 2: (150, 160), 4: (250, 260),
            6: (350, 360), 8: (450, 460),
        })
        return marker_specs(res, state)

    def test_draw_markers_draws_boxes_labels_badges_and_warnings(self):
        cv = FakeCanvas()
        specs = self._answer_specs()
        drawn = draw_markers(cv, specs)
        self.assertEqual(drawn, 5)

        rects = cv.of('rectangle')
        glow = [kw for _a, kw in rects if 'glow' in kw.get('tags', ())]
        boxes = [kw for _a, kw in rects if 'box' in kw.get('tags', ())]
        self.assertEqual(len(glow), 3)              # выборы 0, 4 и 6 (слот 2 открыт)
        self.assertEqual(len(boxes), 5)
        self.assertEqual([kw['outline'] for kw in boxes],
                         [HEART_COLOR, OPENED_COLOR, HEART_COLOR, BIG_COLOR, BIG_COLOR])
        self.assertEqual([kw['width'] for kw in boxes], [3, 2, 3, 3, 3])

        # подписи: «♥ 100%», «♥ 45%», «500 100%», «500 59%», номера 1, 3, 4, два «?»
        texts = cv.texts()
        self.assertEqual(texts.count('♥ 100%'), 1)
        self.assertEqual(texts.count('♥ 45%'), 1)
        self.assertEqual(texts.count('500 100%'), 1)
        self.assertEqual(texts.count('500 59%'), 1)
        self.assertEqual(texts.count('?'), 2)      # слоты 4 и 8
        self.assertIn('1', texts)
        self.assertIn('3', texts)
        self.assertIn('4', texts)
        self.assertNotIn('2', texts)               # слот 2 открыт — без номера
        self.assertNotIn('♥', texts)               # процент всегда с содержимым
        self.assertNotIn('500', texts)
        self.assertEqual(len(cv.of('oval')), 5)    # 3 значка выбора + 2 «?»

        # полоски уверенности: фон + заполнение по доле conf (4 метки, слот 2 открыт)
        tracks = [(a, kw) for a, kw in rects if 'conf-track' in kw.get('tags', ())]
        bars = [(a, kw) for a, kw in rects if 'conf-bar' in kw.get('tags', ())]
        self.assertEqual(len(tracks), 4)
        self.assertEqual(len(bars), 4)
        self.assertEqual({kw['fill'] for _a, kw in tracks}, {CONF_TRACK})
        self.assertEqual([kw['fill'] for _a, kw in bars],
                         [CONF_GREEN, CONF_RED, CONF_GREEN, CONF_RED])
        # полоска начинается у левого края ящика и пропорциональна уверенности
        expected_conf = [1.0, 0.45, 1.0, 0.59]
        for (tr_a, _tr_kw), (bar_a, _bar_kw), c in zip(tracks, bars, expected_conf):
            tx0, ty0, tx1, ty1 = tr_a
            bx0, by0, bx1, by1 = bar_a
            self.assertAlmostEqual(bx0, tx0)
            self.assertAlmostEqual(by0, ty0)
            self.assertAlmostEqual(by1, ty1)
            self.assertAlmostEqual((bx1 - bx0), (tx1 - tx0) * c, places=4)
            self.assertGreater(ty0, 60 + 25.5)     # полоска под нижней границей рамки
            self.assertNotIn(KEY, {str(_bar_kw.get('fill', '')).lower(),
                                   str(_tr_kw.get('fill', '')).lower()})

        # тёмные плашки с содержимым: 4 штуки (слот 2 открыт — без плашки)
        pills = [kw for _a, kw in rects if 'pill' in kw.get('tags', ())]
        self.assertEqual(len(pills), 4)
        self.assertEqual([kw['fill'] for kw in pills],
                         [overlay.PILL_BG] * 4)
        self.assertEqual([kw['outline'] for kw in pills],
                         [HEART_COLOR, HEART_COLOR, BIG_COLOR, BIG_COLOR])

        # крупный жирный текст содержимого (10–12 pt bold) поверх плашек
        content = [(a, kw) for a, kw in cv.of('text') if 'content' in kw.get('tags', ())]
        self.assertEqual([kw['text'] for _a, kw in content],
                         ['♥ 100%', '♥ 45%', '500 100%', '500 59%'])
        self.assertEqual([kw['fill'] for _a, kw in content],
                         [HEART_COLOR, HEART_COLOR, BIG_COLOR, BIG_COLOR])
        for _a, kw in content:
            font = kw['font']
            self.assertEqual(font[0], 'Segoe UI')
            self.assertGreaterEqual(font[1], 10)
            self.assertLessEqual(font[1], 12)
            self.assertEqual(font[2], 'bold')

        # открытый ящик — приглушённый крестик, без плашки и текста
        opened_lines = [kw for _a, kw in cv.of('line') if 'opened-x' in kw.get('tags', ())]
        self.assertEqual(len(opened_lines), 2)
        self.assertEqual({kw['fill'] for kw in opened_lines}, {OPENED_COLOR})

        # цвета значков выбора: сердце — красный, мешок — золотой
        badges = [(a, kw) for a, kw in cv.of('oval') if 'badge' in kw.get('tags', ())]
        self.assertEqual({kw['fill'] for _a, kw in badges}, {HEART_COLOR, BIG_COLOR})

        # KEY никогда не используется при рисовании
        self.assertNotIn(KEY, cv.colors())

    def test_draw_markers_content_pill_is_dark_large_and_before_text(self):
        cv = FakeCanvas()
        specs = [
            dict(slot=0, x=100, y=120, half=20, color=HEART_COLOR, width=3,
                 text='♥', pick=1, low_conf=False, opened=False,
                 kind='heart', icon='heart'),
            dict(slot=1, x=300, y=140, half=20, color=BIG_COLOR, width=3,
                 text='500', pick=None, low_conf=False, opened=False,
                 kind='big', icon='bag'),
        ]
        self.assertEqual(draw_markers(cv, specs), 2)

        kinds = [k for k, _a, _kw in cv.items]
        tags = [kw.get('tags', ()) for _k, _a, kw in cv.items]
        # для каждого ящика: рамка -> плашка -> текст (z-order читаемый)
        box_i = [i for i, t in enumerate(tags) if 'box' in t]
        pill_i = [i for i, t in enumerate(tags) if 'pill' in t]
        label_i = [i for i, t in enumerate(tags) if 'label' in t]
        self.assertEqual(len(box_i), 2)
        self.assertEqual(len(pill_i), 2)
        self.assertEqual(len(label_i), 2)
        self.assertLess(box_i[0], pill_i[0])
        self.assertLess(pill_i[0], label_i[0])
        self.assertLess(box_i[1], pill_i[1])
        self.assertLess(pill_i[1], label_i[1])

        pills = [kw for _k, _a, kw in cv.items
                 if 'pill' in kw.get('tags', ())]
        self.assertEqual(pills[0]['fill'], '#1c1029')
        self.assertNotEqual(pills[0]['fill'].lower(), KEY)
        self.assertEqual(pills[0]['outline'], HEART_COLOR)
        self.assertEqual(pills[1]['fill'], '#1c1029')
        self.assertEqual(pills[1]['outline'], BIG_COLOR)
        # плашка сердца находится над ящиком (по координатам вызова)
        rect_args = [a for k, a, kw in cv.items if k == 'rectangle' and 'pill' in kw.get('tags', ())]
        self.assertEqual(len(rect_args), 2)
        px0, py0, px1, py1 = rect_args[0]
        self.assertAlmostEqual((px0 + px1) / 2.0, 100.0)
        self.assertLessEqual(py1, 120 - 20)       # выше верхней границы рамки (y0=100)
        self.assertEqual(kinds.count('text'), 3)  # ♥, 500 и номер выбора «1»

        # крупный читаемый текст с тёмной подложкой
        content = [kw for k, _a, kw in cv.items
                   if k == 'text' and 'content' in kw.get('tags', ())]
        self.assertEqual([kw['text'] for kw in content], ['♥', '500'])
        self.assertEqual([kw['fill'] for kw in content], [HEART_COLOR, BIG_COLOR])
        for kw in content:
            self.assertGreaterEqual(kw['font'][1], 10)
            self.assertEqual(kw['font'][2], 'bold')

    def test_draw_markers_missing_icon_falls_back_to_kind(self):
        cv = FakeCanvas()
        specs = [
            dict(slot=0, x=10, y=20, half=12, color=HEART_COLOR, width=3,
                 text='♥', pick=None, low_conf=False, opened=False, kind='heart'),
            dict(slot=1, x=50, y=20, half=12, color=BIG_COLOR, width=3,
                 text='500', pick=None, low_conf=False, opened=False, kind='big'),
        ]
        self.assertEqual(draw_markers(cv, specs), 2)
        self.assertEqual(cv.texts(), ['♥', '500'])
        self.assertEqual(len([kw for _a, kw in cv.of('rectangle')
                              if 'pill' in kw.get('tags', ())]), 2)

    def test_draw_markers_empty_and_key_guard(self):
        cv = FakeCanvas()
        self.assertEqual(draw_markers(cv, []), 0)
        self.assertEqual(cv.items, [])

        spec = dict(slot=0, x=10, y=20, half=12, color=KEY, width=2, text='',
                    pick=None, low_conf=False, opened=False, kind='crate')
        self.assertEqual(draw_markers(cv, [spec]), 1)
        self.assertNotIn(KEY, cv.colors())

        # KEY в цвете heart/big тоже подменяется, плашка и текст не прозрачные
        cv2 = FakeCanvas()
        hidden_heart = dict(slot=0, x=40, y=60, half=16, color=KEY, width=3,
                            text='♥', pick=1, low_conf=True, opened=False,
                            kind='heart', icon='heart')
        self.assertEqual(draw_markers(cv2, [hidden_heart]), 1)
        self.assertNotIn(KEY, cv2.colors())
        self.assertIn('♥', cv2.texts())
        self.assertIn('?', cv2.texts())
        self.assertIn(overlay.PILL_BG, cv2.colors())


class RenderTests(unittest.TestCase):
    def test_render_returns_false_for_empty_inputs_and_clears_canvas(self):
        ov = bare_overlay()
        ov.cv.items.append(('rectangle', (), {}))
        res_hidden = make_res(phase='shuffle')
        self.assertFalse(ov.render(None, make_state({0: (10, 10)})))
        self.assertEqual(ov.cv.items, [])
        self.assertFalse(ov.render(res_hidden, None))
        self.assertFalse(ov.render(res_hidden, make_state({}, count=0)))
        self.assertFalse(ov.render(res_hidden, make_state({})))
        self.assertFalse(ov.render(res_hidden, make_state({0: (10, 10)}, count=0)))
        self.assertEqual(ov.cv.items, [])
        # пустой рендер очищает холст один раз; дальше пустые вызовы — no-op
        self.assertEqual(ov.cv.clears, 1)
        self.assertFalse(ov.render(res_hidden, make_state({})))
        self.assertFalse(ov.render(None, None))
        self.assertEqual(ov.cv.clears, 1)

    def test_render_shuffle_unknown_crates_without_text(self):
        ov = bare_overlay()
        res = make_res(phase='shuffle')
        state = make_state({1: (100, 100), 5: (200, 300)}, sides={1: 40, 5: 40})
        self.assertTrue(ov.render(res, state))
        self.assertEqual(len(ov.cv.of('rectangle')), 2)
        self.assertEqual(ov.cv.texts(), [])
        self.assertEqual({kw['outline'] for _a, kw in ov.cv.of('rectangle')},
                         {CRATE_COLOR})
        self.assertEqual(len(ov.cv.of('oval')), 0)
        self.assertEqual(len(ov.cv.of('line')), 0)

    def test_render_shuffle_draws_contents_and_follows_camera(self):
        ov = bare_overlay()
        labels = [UNKNOWN] * N
        labels[2] = HEART
        labels[7] = BIG
        labels[9] = OTHER
        res = make_res(
            phase='shuffle', labels=labels, has_answer=False, picks=[],
            conf=[1.0] * N,
        )
        state = make_state({2: (100, 140), 7: (300, 340), 9: (500, 540)},
                           sides={2: 40, 7: 40, 9: 40})
        self.assertTrue(ov.render(res, state))

        # контент виден: ♥ и 500 с тёмными плашками, у OTHER — только контур
        texts = ov.cv.texts()
        self.assertEqual(texts, ['♥ 100%', '500 100%'])
        pills = [kw for _a, kw in ov.cv.of('rectangle')
                 if 'pill' in kw.get('tags', ())]
        self.assertEqual(len(pills), 2)
        self.assertEqual({kw['fill'] for kw in pills}, {overlay.PILL_BG})
        self.assertEqual({kw['outline'] for kw in pills}, {HEART_COLOR, BIG_COLOR})
        boxes = [kw for _a, kw in ov.cv.of('rectangle')
                 if 'box' in kw.get('tags', ())]
        self.assertEqual([kw['outline'] for kw in boxes],
                         [HEART_COLOR, BIG_COLOR, CRATE_COLOR])
        # полоски уверенности только у heart/big, не у обычного контура
        bars = [kw for _a, kw in ov.cv.of('rectangle')
                if 'conf-bar' in kw.get('tags', ())]
        tracks = [kw for _a, kw in ov.cv.of('rectangle')
                  if 'conf-track' in kw.get('tags', ())]
        self.assertEqual(len(bars), 2)
        self.assertEqual(len(tracks), 2)
        self.assertEqual([kw['fill'] for kw in bars], [CONF_GREEN, CONF_GREEN])

        # камера сдвинулась — маркеры и плашки переехали к новым точкам
        moved = make_state({2: (180, 220), 7: (380, 420), 9: (580, 620)},
                           sides={2: 40, 7: 40, 9: 40})
        self.assertTrue(ov.render(res, moved))
        box_rects = [a for _k, a, kw in ov.cv.items
                     if 'box' in kw.get('tags', ())]
        centers = [((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0) for a in box_rects]
        self.assertEqual(centers, [(180.0, 220.0), (380.0, 420.0), (580.0, 620.0)])
        pill_rects = [a for _k, a, kw in ov.cv.items
                      if 'pill' in kw.get('tags', ())]
        pill_centers_x = [(a[0] + a[2]) / 2.0 for a in pill_rects]
        self.assertEqual(pill_centers_x, [180.0, 380.0])

        # пустой трекер — оверлей гаснет, холст очищен
        self.assertFalse(ov.render(res, make_state({})))
        self.assertEqual(ov.cv.items, [])

    def test_render_clears_previous_frame_and_draws_answer(self):
        ov = bare_overlay()
        hidden = make_res(phase='shuffle')
        self.assertTrue(ov.render(hidden, make_state({1: (100, 100)})))
        self.assertEqual(len(ov.cv.of('rectangle')), 1)

        labels = [UNKNOWN] * N
        labels[0] = HEART
        res = make_res(labels=labels, picks=[0], has_answer=True)
        self.assertTrue(ov.render(res, make_state({0: (50, 60), 1: (100, 100)})))
        # старый маркер слота 1 исчез: 1 свечение + 2 рамки + 1 плашка + полоска(2)
        rects = [kw for _a, kw in ov.cv.of('rectangle')]
        self.assertEqual(len(rects), 6)
        self.assertEqual(len([kw for kw in rects if 'glow' in kw.get('tags', ())]), 1)
        self.assertEqual(len([kw for kw in rects if 'box' in kw.get('tags', ())]), 2)
        self.assertEqual(len([kw for kw in rects if 'pill' in kw.get('tags', ())]), 1)
        self.assertEqual(len([kw for kw in rects if 'conf-track' in kw.get('tags', ())]), 1)
        self.assertEqual(len([kw for kw in rects if 'conf-bar' in kw.get('tags', ())]), 1)
        self.assertIn('♥ 100%', ov.cv.texts())
        self.assertIn('1', ov.cv.texts())

    def test_render_paused_and_extra_hud(self):
        ov = bare_overlay()
        res = make_res(phase='shuffle')
        state = make_state({0: (10, 10)})

        self.assertTrue(ov.render(res, state, paused=True))
        self.assertEqual(ov.cv.texts(), ['ПАУЗА'])

        self.assertTrue(ov.render(res, state, extra='fps 30'))
        self.assertEqual(ov.cv.texts(), ['fps 30'])

        self.assertTrue(ov.render(res, state, paused=True, extra='fps 30'))
        self.assertEqual(ov.cv.texts(), ['ПАУЗА  ·  fps 30'])

        # paused на самом Result тоже учитывается
        res_paused = make_res(phase='shuffle', paused=True)
        self.assertTrue(ov.render(res_paused, state))
        self.assertEqual(ov.cv.texts(), ['ПАУЗА'])

        # без паузы и extra подсказки нет
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.texts(), [])

    # ------------------------------------------------------------------
    # Кэш отрисовки: одинаковый кадр не трогает холст
    def test_render_identical_inputs_skips_redraw(self):
        ov = bare_overlay()
        labels = [UNKNOWN] * N
        labels[2] = HEART
        labels[7] = BIG
        res = make_res(phase='shuffle', labels=labels, has_answer=False)
        state = make_state({2: (100.2, 140.3), 7: (300.0, 340.0)},
                           sides={2: 40, 7: 40})
        self.assertTrue(ov.render(res, state, extra='fps 60'))
        self.assertEqual(ov.cv.clears, 1)
        items_first = list(ov.cv.items)
        self.assertTrue(items_first)

        # тот же кадр (даже новые объекты с теми же данными) — без перерисовки
        same_res = make_res(phase='shuffle', labels=list(labels), has_answer=False)
        same_state = make_state({2: (100.4, 140.1), 7: (300.3, 340.2)},
                                sides={2: 40, 7: 40})
        self.assertTrue(ov.render(res, state, extra='fps 60'))
        self.assertTrue(ov.render(same_res, same_state, extra='fps 60'))
        self.assertEqual(ov.cv.clears, 1)
        self.assertEqual(len(ov.cv.items), len(items_first))

        # сдвиг точек на 1 px меняет ключ и перерисовывает маркеры
        moved = make_state({2: (104.0, 140.0), 7: (300.0, 340.0)},
                           sides={2: 40, 7: 40})
        self.assertTrue(ov.render(res, moved, extra='fps 60'))
        self.assertEqual(ov.cv.clears, 2)
        box_rects = [a for _k, a, kw in ov.cv.items
                     if 'box' in kw.get('tags', ())]
        centers = [((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0) for a in box_rects]
        self.assertEqual(centers, [(104.0, 140.0), (300.0, 340.0)])
        # и снова тот же кадр — кэш
        self.assertTrue(ov.render(res, moved, extra='fps 60'))
        self.assertEqual(ov.cv.clears, 2)

    def test_render_changed_visual_fields_redraw(self):
        ov = bare_overlay()
        labels = [UNKNOWN] * N
        labels[0] = HEART
        labels[2] = BIG
        res = make_res(
            phase='settled', labels=labels, picks=[0], opened=set(),
            conf=[1.0] * N, has_answer=True,
        )
        state = make_state({0: (50, 60), 2: (150, 160)}, sides={0: 40, 2: 40})
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 1)

        # пауза меняет HUD -> перерисовка
        self.assertTrue(ov.render(res, state, paused=True))
        self.assertEqual(ov.cv.clears, 2)
        self.assertIn('ПАУЗА', ov.cv.texts())
        # повтор с той же паузой — кэш
        self.assertTrue(ov.render(res, state, paused=True))
        self.assertEqual(ov.cv.clears, 2)
        # extra меняет HUD -> перерисовка
        self.assertTrue(ov.render(res, state, paused=True, extra='fps 30'))
        self.assertEqual(ov.cv.clears, 3)
        self.assertIn('ПАУЗА  ·  fps 30', ov.cv.texts())

        # смена выбора/метки/уверенности/открытых меняет ключ -> перерисовка
        res2 = make_res(
            phase='settled', labels=labels, picks=[2, 0], opened={2},
            conf=[0.3 if i == 0 else 1.0 for i in range(N)], has_answer=True,
        )
        self.assertTrue(ov.render(res2, state))
        self.assertEqual(ov.cv.clears, 4)
        texts = ov.cv.texts()
        self.assertNotIn('ПАУЗА', texts)
        self.assertIn('?', texts)          # низкая уверенность у слота 0
        self.assertIn('2', texts)          # слот 0 выбран вторым (pick=2)
        self.assertNotIn('1', texts)       # слот 2 открыт — без номера выбора
        self.assertEqual(len([kw for _a, kw in ov.cv.of('line')
                              if 'opened-x' in kw.get('tags', ())]), 2)
        # тот же новый кадр — кэш
        self.assertTrue(ov.render(res2, state))
        self.assertEqual(ov.cv.clears, 4)

    def test_render_empty_clears_canvas_once_then_noop(self):
        ov = bare_overlay()
        res = make_res(phase='shuffle')
        state = make_state({1: (100, 100)})
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 1)
        self.assertTrue(ov.cv.items)

        # пустой трекер: очистка ровно один раз
        self.assertFalse(ov.render(res, make_state({})))
        self.assertEqual(ov.cv.clears, 2)
        self.assertEqual(ov.cv.items, [])
        # последующие пустые вызовы (count=0, None, res None) — no-op
        self.assertFalse(ov.render(res, make_state({}, count=0)))
        self.assertFalse(ov.render(res, None))
        self.assertFalse(ov.render(None, state))
        self.assertFalse(ov.render(res, make_state({1: (100, 100)}, count=0)))
        self.assertEqual(ov.cv.clears, 2)

        # после пустого кадра непустой снова рисуется
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 3)
        self.assertTrue(ov.cv.items)

    def test_render_cache_reset_on_show_hide_place_region(self):
        ov = bare_overlay()
        ov.win = FakeWin()
        res = make_res(phase='shuffle')
        state = make_state({1: (100, 100)})

        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 1)
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 1)

        # show() сбрасывает кэш — следующий render перерисовывает
        with patch.object(overlay, 'IS_WIN', True), patch.object(ov, '_apply_styles', return_value=True), \
                patch.object(overlay, '_set_pos', return_value=True) as position:
            self.assertTrue(ov.show())
            flags = position.call_args.args[-1]
            self.assertTrue(flags & overlay.SWP_NOACTIVATE)
            self.assertTrue(flags & overlay.SWP_SHOWWINDOW)
            self.assertEqual((ov.win.lifted, ov.win.deiconified), (0, 0))
        self.assertIsNone(ov._render_key)
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 2)
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 2)

        # hide() сбрасывает кэш
        ov.hide()
        self.assertIsNone(ov._render_key)
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 3)
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 3)

        # place_region() (перемещение/ресайз) сбрасывает кэш
        self.assertTrue(ov.place_region((10, 20, 640, 480)))
        self.assertIsNone(ov._render_key)
        self.assertEqual(ov.cv.config.get('width'), 640)
        self.assertEqual(ov.cv.config.get('height'), 480)
        clears_after_place = ov.cv.clears
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, clears_after_place + 1)
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, clears_after_place + 1)

        # destroy() сбрасывает кэш; после destroy render — False
        ov.destroy()
        self.assertIsNone(ov._render_key)
        self.assertFalse(ov.render(res, state))
        self.assertTrue(ov.win.destroyed)

    def test_keep_on_top_throttled(self):
        ov = bare_overlay()
        ov.win = None
        ov._topmost_at = 0.0
        # без видимого окна Win32-вызов не падает и не требует Tk
        first = ov._keep_on_top()
        self.assertIn(first, (True, False))
        self.assertFalse(ov._keep_on_top())   # сразу же — троттлинг


class ConfidenceOverlayTests(unittest.TestCase):
    def test_conf_helpers_thresholds_and_text(self):
        self.assertEqual(conf_color(0.80), CONF_GREEN)
        self.assertEqual(conf_color(0.7999), CONF_GOLD)
        self.assertEqual(conf_color(0.60), CONF_GOLD)
        self.assertEqual(conf_color(0.5999), CONF_RED)
        self.assertEqual(conf_color(1.0), CONF_GREEN)
        self.assertEqual(conf_color(0.0), CONF_RED)
        self.assertEqual(conf_color(5), CONF_GREEN)      # clamp 0..1
        self.assertEqual(conf_color(-1), CONF_RED)
        self.assertEqual(conf_color('bad'), overlay.MUTED)
        self.assertEqual(conf_color(None), overlay.MUTED)
        self.assertEqual(conf_text(0.94), '94%')
        self.assertEqual(conf_text(0.996), '100%')
        self.assertEqual(conf_text(0.0), '0%')
        self.assertEqual(conf_text(1.2), '100%')
        self.assertEqual(conf_text(-0.5), '0%')
        self.assertEqual(conf_text('bad'), '?')
        self.assertEqual(conf_text(None), '?')
        self.assertEqual(conf_text(float('nan')), '?')

    def _draw_one(self, kind, conf, low_conf=False):
        cv = FakeCanvas()
        spec = dict(slot=0, x=100, y=100, half=20, color=BIG_COLOR, width=3,
                    text='500', pick=None, low_conf=low_conf, opened=False,
                    kind=kind, icon='bag' if kind == 'big' else 'heart', conf=conf)
        self.assertEqual(draw_markers(cv, [spec]), 1)
        return cv

    def test_draw_bar_colors_thresholds_and_zero(self):
        for conf, color in ((0.80, CONF_GREEN), (0.79, CONF_GOLD), (0.60, CONF_GOLD),
                            (0.59, CONF_RED), (0.0, None)):
            cv = self._draw_one('big', conf)
            bars = [kw for _a, kw in cv.of('rectangle') if 'conf-bar' in kw.get('tags', ())]
            tracks = [kw for _a, kw in cv.of('rectangle') if 'conf-track' in kw.get('tags', ())]
            self.assertEqual(len(tracks), 1, conf)
            if color is None:
                self.assertEqual(bars, [])       # при 0% заполнения нет
            else:
                self.assertEqual([kw['fill'] for kw in bars], [color], conf)

    def test_draw_skips_conf_for_crates_opened_and_missing(self):
        # обычный контур и открытый ящик не получают полоску/процент
        cv = FakeCanvas()
        crate = dict(slot=0, x=50, y=50, half=20, color=CRATE_COLOR, width=2, text='',
                     pick=None, low_conf=False, opened=False, kind='crate', icon='crate', conf=1.0)
        opened = dict(slot=1, x=150, y=50, half=20, color=OPENED_COLOR, width=2, text='',
                      pick=None, low_conf=False, opened=True, kind='opened', icon='opened', conf=0.5)
        self.assertEqual(draw_markers(cv, [crate, opened]), 2)
        self.assertEqual([kw for _a, kw in cv.of('rectangle')
                          if any('conf' in t for t in kw.get('tags', ()))], [])
        self.assertEqual(cv.texts(), [])

    def test_draw_pill_includes_percent_and_bar_below_box(self):
        cv = self._draw_one('big', 0.82)
        self.assertEqual(cv.texts(), ['500 82%'])
        content = [(a, kw) for a, kw in cv.of('text') if 'content' in kw.get('tags', ())]
        self.assertEqual([kw['text'] for _a, kw in content], ['500 82%'])
        self.assertEqual([kw['fill'] for _a, kw in content], [BIG_COLOR])
        box = [a for k, a, kw in cv.items if k == 'rectangle' and 'box' in kw.get('tags', ())][0]
        bar = [a for k, a, kw in cv.items if k == 'rectangle' and 'conf-bar' in kw.get('tags', ())][0]
        self.assertGreater(bar[1], box[3])       # полоска ниже рамки ящика
        self.assertAlmostEqual((bar[2] - bar[0]) / (box[2] - box[0]), 0.82, places=4)

    def test_render_conf_change_redraws_and_same_percent_is_cached(self):
        ov = bare_overlay()
        labels = [UNKNOWN] * N
        labels[0] = HEART
        state = make_state({0: (50, 60)}, sides={0: 40})
        conf = [1.0] * N
        conf[0] = 0.94
        res = make_res(phase='settled', labels=labels, picks=[0], has_answer=True, conf=conf)
        self.assertTrue(ov.render(res, state))
        self.assertEqual(ov.cv.clears, 1)
        self.assertIn('♥ 94%', ov.cv.texts())
        # та же уверенность / тот же процент (0.944 -> 94%) — кэш
        conf2 = list(conf)
        conf2[0] = 0.944
        res2 = make_res(phase='settled', labels=labels, picks=[0], has_answer=True, conf=conf2)
        self.assertTrue(ov.render(res2, state))
        self.assertEqual(ov.cv.clears, 1)
        # изменилась уверенность (другой процент) — перерисовка
        conf3 = list(conf)
        conf3[0] = 0.82
        res3 = make_res(phase='settled', labels=labels, picks=[0], has_answer=True, conf=conf3)
        self.assertTrue(ov.render(res3, state))
        self.assertEqual(ov.cv.clears, 2)
        self.assertIn('♥ 82%', ov.cv.texts())
        # смена цвета на границе 0.80 при том же округлении 0.80 — перерисовка
        conf4 = list(conf)
        conf4[0] = 0.799
        res4 = make_res(phase='settled', labels=labels, picks=[0], has_answer=True, conf=conf4)
        self.assertTrue(ov.render(res4, state))
        self.assertEqual(ov.cv.clears, 3)
        bars = [kw for _a, kw in ov.cv.of('rectangle') if 'conf-bar' in kw.get('tags', ())]
        self.assertEqual([kw['fill'] for kw in bars], [CONF_GOLD])
        self.assertIn('♥ 80%', ov.cv.texts())
        conf5 = list(conf)
        conf5[0] = 0.801
        res5 = make_res(phase='settled', labels=labels, picks=[0], has_answer=True, conf=conf5)
        self.assertTrue(ov.render(res5, state))
        self.assertEqual(ov.cv.clears, 4)
        bars = [kw for _a, kw in ov.cv.of('rectangle') if 'conf-bar' in kw.get('tags', ())]
        self.assertEqual([kw['fill'] for kw in bars], [CONF_GREEN])

    def test_render_opened_and_crate_do_not_draw_conf_even_with_low_values(self):
        ov = bare_overlay()
        labels = [UNKNOWN] * N
        labels[0] = BIG
        conf = [1.0] * N
        conf[0] = 0.1
        res = make_res(phase='opening', labels=labels, picks=[0], opened={0},
                       has_answer=True, conf=conf)
        state = make_state({0: (80, 90), 1: (180, 190)}, sides={0: 40, 1: 40})
        self.assertTrue(ov.render(res, state))
        self.assertEqual([kw for _a, kw in ov.cv.of('rectangle')
                          if any('conf' in t for t in kw.get('tags', ()))], [])
        self.assertEqual(ov.cv.texts(), [])


class TkOverlayTests(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk
            self.tk = tk
            self.root = tk.Tk()
            self.root.withdraw()
        except Exception as exc:  # нет Tk/дисплея — тест пропускается
            self.skipTest(f'Tk недоступен: {exc}')

    def tearDown(self):
        try:
            self.root.destroy()
        except Exception:
            pass

    def test_overlay_window_hidden_placed_and_renders(self):
        ov = OverlayWindow(self.root)
        try:
            self.assertFalse(ov._visible)
            self.assertIsNone(ov._region)
            self.assertEqual(ov.cv.cget('bg'), KEY)
            self.assertEqual(ov.win.cget('bg'), KEY)
            self.assertTrue(bool(ov.win.overrideredirect()))
            self.assertIsInstance(ov.hidden_from_capture, bool)
            if overlay.IS_WIN and ov.hwnd:
                need = _ex_style_flags()
                self.assertTrue(ov.hwnd > 0)
                self.assertEqual(ov.ex_style & need, need)
                self.assertEqual(ov._ex_style_flags() & need, need)

            # регион с отрицательными координатами (второй монитор)
            self.assertTrue(ov.place_region((-1920, 40, 1280, 720)))
            self.assertEqual(ov._region, (-1920, 40, 1280, 720))
            self.assertEqual(int(ov.cv.cget('width')), 1280)
            self.assertEqual(int(ov.cv.cget('height')), 720)

            # размеры зажимаются до >= 1
            self.assertTrue(ov.place_region((10, 20, 0, -5)))
            self.assertEqual(ov._region, (10, 20, 1, 1))

            self.assertTrue(ov.place_region((0, 0, 640, 480)))
            labels = [UNKNOWN] * N
            labels[3] = HEART
            res = make_res(labels=labels, picks=[3], has_answer=True)
            state = make_state({3: (320, 240)}, sides={3: 40})
            self.assertTrue(ov.render(res, state))
            items = ov.cv.find_all()
            self.assertGreater(len(items), 3)
            self.assertFalse(ov.render(res, make_state({})))
            # CanvasPool hides unused primitives and reuses their ids on return.
            self.assertIsNone(ov.cv.bbox('all'))
            self.assertFalse(ov.cv.find_withtag('content'))
            self.assertTrue(ov.render(res, state))
            self.assertIsNotNone(ov.cv.bbox('all'))
            self.assertEqual(ov.cv.find_all(), items)

            ov.hide()
            self.assertFalse(ov._visible)
        finally:
            ov.destroy()
        self.assertFalse(ov._visible)


if __name__ == '__main__':
    unittest.main()
