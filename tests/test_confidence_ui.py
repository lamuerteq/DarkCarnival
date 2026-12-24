"""Тесты индикатора уверенности в окне-схеме (ui.py)."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from darkcarnival import ui
from darkcarnival.session import IDLE, OPENING, REVEAL, SETTLED, Result
from darkcarnival.vision import BIG, HEART, OTHER, UNKNOWN, N_SLOTS


def make_res(**kw):
    base = dict(
        t=0.0, phase=SETTLED, labels=[UNKNOWN] * N_SLOTS,
        preview=[UNKNOWN] * N_SLOTS, opened=set(), picks=[],
        conf=[1.0] * N_SLOTS, has_answer=True, paused=False,
        bursts=7, in_burst=False, crates=24, finished=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class ConfidenceHelperTests(unittest.TestCase):
    def test_conf_color_thresholds(self):
        self.assertEqual(ui.conf_color(0.80), '#5fe3a1')
        self.assertEqual(ui.conf_color(1.0), '#5fe3a1')
        self.assertEqual(ui.conf_color(0.7999), '#f5c542')
        self.assertEqual(ui.conf_color(0.60), '#f5c542')
        self.assertEqual(ui.conf_color(0.5999), '#ff4d6d')
        self.assertEqual(ui.conf_color(0.0), '#ff4d6d')
        # зажим в 0..1
        self.assertEqual(ui.conf_color(7), ui.GREEN)
        self.assertEqual(ui.conf_color(-3), ui.RED)
        # битые значения не роняют
        for bad in (None, 'x', float('nan'), float('inf')):
            self.assertEqual(ui.conf_color(bad), ui.MUTED)

    def test_conf_text_format_and_clamp(self):
        self.assertEqual(ui.conf_text(0.94), '94%')
        self.assertEqual(ui.conf_text(0.876), '88%')
        self.assertEqual(ui.conf_text(0.600), '60%')
        self.assertEqual(ui.conf_text(1.2), '100%')
        self.assertEqual(ui.conf_text(-0.5), '0%')
        self.assertEqual(ui.conf_text(0), '0%')
        self.assertEqual(ui.conf_text(1), '100%')
        self.assertEqual(ui.conf_text(None), '?')
        self.assertEqual(ui.conf_text('bad'), '?')
        self.assertEqual(ui.conf_text(float('nan')), '?')

    def test_pick_names_include_confidence_percent(self):
        labels = [UNKNOWN] * N_SLOTS
        labels[7] = HEART
        labels[3] = BIG
        labels[10] = BIG
        conf = [1.0] * N_SLOTS
        conf[7] = 0.94
        conf[3] = 0.82
        conf[10] = 0.71
        res = make_res(labels=labels, picks=[7, 3, 10], conf=conf, has_answer=True)
        self.assertEqual(ui._pick_names(res),
                         ['♥ #7 94%', '500 #3 82%', '500 #10 71%'])
        self.assertEqual(ui._pick_names(res), ['♥ #7 94%', '500 #3 82%', '500 #10 71%'])
        # зажим и округление
        conf2 = list(conf)
        conf2[7] = 5.0
        conf2[3] = 0.876
        conf2[10] = -1.0
        res2 = make_res(labels=labels, picks=[7, 3, 10], conf=conf2, has_answer=True)
        self.assertEqual(ui._pick_names(res2), ['♥ #7 100%', '500 #3 88%', '500 #10 0%'])

    def test_pick_names_omit_percent_when_conf_missing_or_broken(self):
        labels = [UNKNOWN] * N_SLOTS
        labels[1] = HEART
        labels[2] = BIG
        res = make_res(labels=labels, picks=[1, 2], conf=None, has_answer=True)
        self.assertEqual(ui._pick_names(res), ['♥ #1', '500 #2'])
        # список короче / битые элементы — процент только где есть валидное число
        res2 = make_res(labels=labels, picks=[1, 2], conf=[1.0, 0.9], has_answer=True)
        self.assertEqual(ui._pick_names(res2), ['♥ #1 90%', '500 #2'])
        res3 = make_res(labels=labels, picks=[1, 2], conf=['oops', None], has_answer=True)
        self.assertEqual(ui._pick_names(res3), ['♥ #1', '500 #2'])

    def test_status_detail_uses_pick_names_with_percent(self):
        labels = [UNKNOWN] * N_SLOTS
        labels[7] = HEART
        labels[3] = BIG
        labels[10] = BIG
        conf = [1.0] * N_SLOTS
        conf[7] = 0.94
        conf[3] = 0.82
        conf[10] = 0.71
        res = make_res(labels=labels, picks=[7, 3, 10], conf=conf, has_answer=True)
        head, detail, col = ui._status(res)
        self.assertEqual(head, 'ГОТОВО — выбирай')
        self.assertEqual(detail, '♥ #7 94%   500 #3 82%   500 #10 71%')
        self.assertEqual(col, ui.GREEN)
        text, _col = ui.status_text(res)
        self.assertIn('♥ #7 94%', text)
        self.assertIn('500 #10 71%', text)
        # вскрытие и итог тоже показывают проценты
        res_open = make_res(phase=OPENING, labels=labels, picks=[7, 3],
                            opened={10}, conf=conf, has_answer=True)
        self.assertEqual(ui._status(res_open)[1], '♥ #7 94%   500 #3 82%')
        res_fin = make_res(phase=IDLE, finished=True, labels=labels,
                           picks=[7], conf=conf, has_answer=True)
        self.assertEqual(ui._status(res_fin)[1], 'итог: ♥ #7 94%')

    def test_reveal_status_does_not_show_confidence(self):
        preview = [UNKNOWN] * N_SLOTS
        preview[0] = HEART
        preview[1] = BIG
        labels = [UNKNOWN] * N_SLOTS
        labels[0] = HEART
        conf = [0.1] * N_SLOTS
        res = make_res(phase=REVEAL, preview=preview, labels=labels,
                       picks=[0], conf=conf, has_answer=True)
        head, detail, col = ui._status(res)
        self.assertEqual(head, 'показ лута — запоминаю')
        self.assertEqual(detail, '500: 1    ♥: 1')
        self.assertEqual(col, ui.BLUE)
        self.assertNotIn('%', detail)

    def test_overall_conf_average_over_valuable_non_opened(self):
        labels = [OTHER] * N_SLOTS
        labels[0] = HEART
        labels[2] = BIG
        labels[4] = BIG
        labels[6] = BIG
        conf = [0.2] * N_SLOTS
        conf[0] = 0.9
        conf[2] = 0.7
        conf[4] = 0.1      # открыт — не учитывается
        conf[6] = 0.5
        res = make_res(labels=labels, conf=conf, opened={4}, has_answer=True)
        self.assertAlmostEqual(ui.overall_conf(res), (0.9 + 0.7 + 0.5) / 3)
        self.assertEqual(ui.overall_conf(res, labels, {4}, 'answer'), (0.9 + 0.7 + 0.5) / 3)
        # нет ценных слотов / conf / reveal — None
        self.assertIsNone(ui.overall_conf(make_res(labels=[UNKNOWN] * N_SLOTS)))
        self.assertIsNone(ui.overall_conf(make_res(labels=labels, conf=None)))
        self.assertIsNone(ui.overall_conf(make_res(phase=REVEAL, labels=labels, conf=conf)))
        self.assertIsNone(ui.overall_conf(None))


class GridWindowConfidenceCacheTests(unittest.TestCase):
    def make_window(self):
        gw = ui.GridWindow.__new__(ui.GridWindow)
        gw._key = None
        gw.stat = Mock()
        gw._keep_on_top = Mock()
        gw._draw_head = Mock()
        gw._draw_status = Mock()
        gw._draw_grid = Mock()
        return gw

    def test_cache_redraws_on_conf_and_color_change(self):
        gw = self.make_window()
        labels = [UNKNOWN] * N_SLOTS
        labels[0] = HEART
        conf = [1.0] * N_SLOTS
        conf[0] = 0.941
        res = Result(phase=SETTLED, labels=labels, picks=[0], conf=conf,
                     has_answer=True, crates=24)
        gw.render(res, False, '')
        self.assertEqual(gw._draw_grid.call_count, 1)
        stat = gw.stat.config.call_args[1]['text']
        self.assertIn('уверенность 94%', stat)

        # тот же процент и то же округление 0.94 — кэш
        conf2 = list(conf)
        conf2[0] = 0.942
        res2 = Result(phase=SETTLED, labels=labels, picks=[0], conf=conf2,
                      has_answer=True, crates=24)
        gw.render(res2, False, '')
        self.assertEqual(gw._draw_grid.call_count, 1)

        # другой процент — перерисовка
        conf3 = list(conf)
        conf3[0] = 0.82
        res3 = Result(phase=SETTLED, labels=labels, picks=[0], conf=conf3,
                      has_answer=True, crates=24)
        gw.render(res3, False, '')
        self.assertEqual(gw._draw_grid.call_count, 2)
        self.assertIn('уверенность 82%', gw.stat.config.call_args[1]['text'])

        # граница цвета 0.80 при одинаковом округлении 0.80 — перерисовка
        conf4 = list(conf)
        conf4[0] = 0.799
        res4 = Result(phase=SETTLED, labels=labels, picks=[0], conf=conf4,
                      has_answer=True, crates=24)
        gw.render(res4, False, '')
        self.assertEqual(gw._draw_grid.call_count, 3)
        conf5 = list(conf)
        conf5[0] = 0.801
        res5 = Result(phase=SETTLED, labels=labels, picks=[0], conf=conf5,
                      has_answer=True, crates=24)
        gw.render(res5, False, '')
        self.assertEqual(gw._draw_grid.call_count, 4)

    def test_cache_survives_broken_conf_values(self):
        gw = self.make_window()
        labels = [UNKNOWN] * N_SLOTS
        labels[0] = HEART
        conf = ['oops', None, float('nan')] + [1.0] * (N_SLOTS - 3)
        res = make_res(labels=labels, picks=[0], conf=conf, has_answer=True)
        gw.render(res, False, '')
        self.assertEqual(gw._draw_grid.call_count, 1)
        gw.render(make_res(labels=labels, picks=[0], conf=list(conf), has_answer=True), False, '')
        self.assertEqual(gw._draw_grid.call_count, 1)


class TkGridConfidenceTests(unittest.TestCase):
    def setUp(self):
        try:
            self.tk = __import__('tkinter')
            self.root = self.tk.Tk()
            self.root.withdraw()
        except Exception as exc:      # нет Tk/дисплея — тест пропускается
            self.skipTest(f'Tk недоступен: {exc}')

    def tearDown(self):
        try:
            self.root.destroy()
        except Exception:
            pass

    def _canvas_texts(self, cv):
        return {cv.itemcget(i, 'text'): i for i in cv.find_all()
                if cv.type(i) == 'text'}

    def test_cells_draw_conf_bar_percent_and_question_mark(self):
        gw = ui.GridWindow(self.root)
        try:
            labels = [OTHER] * N_SLOTS
            labels[0] = HEART
            labels[1] = BIG
            labels[2] = BIG
            labels[3] = BIG
            conf = [0.94] * N_SLOTS
            conf[1] = 0.82
            conf[2] = 0.45      # низкая — красная, с «?»
            conf[3] = 0.99      # открыт — без полоски/процента
            res = make_res(phase=SETTLED, labels=labels, picks=[0, 1],
                           opened={3}, conf=conf, has_answer=True, bursts=7)
            gw.render(res, False, '')
            self.root.update_idletasks()

            texts = self._canvas_texts(gw.cv)
            self.assertIn('94%', texts)
            self.assertIn('82%', texts)
            self.assertIn('45%', texts)
            self.assertNotIn('99%', texts)
            self.assertEqual(sum(1 for t in texts if t == '?'), 1)
            # индекс слота 0..23 на месте и не затёрт
            for k in range(N_SLOTS):
                self.assertIn(str(k), texts)

            green, gold, red = '#5fe3a1', '#f5c542', '#ff4d6d'
            self.assertEqual(gw.cv.itemcget(texts['94%'], 'fill'), green)
            self.assertEqual(gw.cv.itemcget(texts['82%'], 'fill'), green)
            self.assertEqual(gw.cv.itemcget(texts['45%'], 'fill'), red)
            self.assertNotEqual(green, gold)

            bars = gw.cv.find_withtag('conf-bar')
            tracks = gw.cv.find_withtag('conf-track')
            self.assertEqual(len(bars), 3)
            self.assertEqual(len(tracks), 3)
            # ширина заполнения пропорциональна уверенности
            ratios = []
            for bar in bars:
                bx0, _by0, bx1, _by1 = gw.cv.coords(bar)
                tx0, _ty0, tx1, _ty1 = gw.cv.coords(tracks[0])
                ratios.append(round((bx1 - bx0) / (tx1 - tx0), 2))
            self.assertEqual(sorted(ratios), [0.45, 0.82, 0.94])
            fills = sorted(gw.cv.itemcget(i, 'fill') for i in bars)
            self.assertEqual(fills, sorted([green, green, red]))
            # полоска ниже середины ячейки, процент — слева от индекса слота
            for bar in bars:
                bx0, by0, bx1, by1 = gw.cv.coords(bar)
                self.assertGreater(by0, gw.CH - 16)
            pct_item = texts['94%']
            self.assertLess(gw.cv.coords(pct_item)[0], gw.cv.coords(tracks[0])[0])
            # общая уверенность в строке статистики
            self.assertIn('уверенность 74%', gw.stat.cget('text'))
            # в статусе — проценты выбранных ящиков
            stat_texts = [gw.stat_cv.itemcget(i, 'text') for i in gw.stat_cv.find_all()
                          if gw.stat_cv.type(i) == 'text']
            self.assertIn('♥ #0 94%   500 #1 82%', stat_texts)
        finally:
            gw.destroy()

    def test_reveal_preview_skips_conf_bars_percent_and_question(self):
        gw = ui.GridWindow(self.root)
        try:
            preview = [OTHER] * N_SLOTS
            preview[0] = HEART
            preview[1] = BIG
            conf = [0.1] * N_SLOTS
            res = make_res(phase=REVEAL, preview=preview, labels=preview,
                           picks=[0], conf=conf, has_answer=True)
            gw.render(res, False, '')
            self.root.update_idletasks()
            self.assertEqual(gw.cv.find_withtag('conf-bar'), ())
            self.assertEqual(gw.cv.find_withtag('conf-track'), ())
            self.assertEqual(gw.cv.find_withtag('conf-text'), ())
            texts = self._canvas_texts(gw.cv)
            self.assertNotIn('?', texts)
            self.assertFalse(any('%' in t for t in texts))
            self.assertNotIn('уверенность', gw.stat.cget('text'))
        finally:
            gw.destroy()


if __name__ == '__main__':
    unittest.main()
