"""Открытия ящиков по Evidence: цветной герой перед целым ящиком — не открытие."""
import unittest

import cv2
import numpy as np

from darkcarnival import config, vision
from darkcarnival.session import Session, SETTLED, OPENING
from darkcarnival.vision import N_SLOTS, BIG, HEART, Grid, Evidence

BG = (20, 20, 20)          # тёмный пьедестал/земля: V=20, S=0 (не «чёрный кадр»)
LID = (90, 90, 90)         # серая крышка: V=90, S=0
ORANGE = (0, 120, 220)     # насыщенный оранжевый герой (BGR)
RED = (0, 0, 220)


def make_settled():
    cfg = config.default_config()
    s = Session(Grid.from_config(cfg, 1440, 810), cfg)
    s.t = 4.0
    s._lock()
    s.reveal = [BIG] * N_SLOTS
    s.reveal_slot_conf = [1.0] * N_SLOTS
    s.labels = [BIG] * N_SLOTS
    s.decoder.content = list(range(N_SLOTS))
    s.decoder.bursts = [dict(pairs=[(0, 1)], lonely=[], margin=0.5, quality=1)
                        for _ in range(7)]
    s.has_answer = True
    s.phase = SETTLED
    s.t = 10.0
    s.pause('волна 7 подтверждена', recover=True)
    return s


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.s = make_settled()
        self.grid = self.s.grid
        self.base = np.empty((self.grid.h, self.grid.w, 3), np.uint8)
        self.base[:] = BG
        for k in range(N_SLOTS):
            self._disc(self.base, k, 0.50, LID)

    def _disc(self, frame, k, rf, color):
        x, y = self.grid.slots[k]
        sd = self.grid.side[k]
        cv2.circle(frame, (int(round(x)), int(round(y))), int(round(rf * sd)),
                   color, -1, cv2.LINE_AA)

    def intact_frame(self):
        return self.base.copy()

    def empty_frame(self, slot, color=BG):
        fr = self.base.copy()
        self._disc(fr, slot, 0.75, color)
        return fr

    def hero_frame(self, slot, color=ORANGE):
        return self.empty_frame(slot, color)

    def debris_frame(self, slot):
        fr = self.empty_frame(slot)
        x, y = self.grid.slots[slot]
        sd = self.grid.side[slot]
        cv2.circle(fr, (int(round(x + 0.50 * sd)), int(round(y))),
                   int(round(0.40 * sd)), ORANGE, -1, cv2.LINE_AA)
        return fr

    def flash_frame(self):
        fr = self.base.copy()
        for k in range(N_SLOTS):
            self._disc(fr, k, 0.75, LID)
        return fr

    def feed(self, frame, t0, t1, dt=0.05, session=None):
        s = session or self.s
        evid = Evidence(frame, self.grid)
        occ = evid.occupancy()
        t = t0
        while t <= t1 + 1e-9:
            s.t = t
            s._update_openings(occ, evid)
            t += dt
        return s, evid, occ

    def opened_times(self, s):
        return [t for t, txt in s.log if txt.startswith('открыт ящик')]

    def test_colorful_hero_over_intact_crate_does_not_open(self):
        for color in (ORANGE, RED):
            with self.subTest(color=color):
                s = make_settled()
                frame = self.hero_frame(5, color)
                self.feed(frame, 10.0, 13.0, session=s)   # 3 секунды герой перед ящиком
                self.assertEqual(s.opened, set())
                self.assertEqual(s.phase, SETTLED)
                self.assertEqual(self.opened_times(s), [])

    def test_dark_empty_pedestal_opens_within_hold(self):
        frame = self.empty_frame(5)
        s, _, _ = self.feed(frame, 10.0, 11.0)
        self.assertEqual(s.opened, {5})
        self.assertEqual(s.phase, OPENING)
        self.assertTrue(s.decoder.excluded[5])
        times = self.opened_times(s)
        self.assertEqual(len(times), 1)
        self.assertLessEqual(times[0] - 10.0, 0.40)   # OPEN_HOLD_S=0.25 + кадр
        self.assertGreaterEqual(times[0] - 10.0, 0.20)

    def test_open_with_brief_colorful_debris_opens(self):
        frame = self.debris_frame(5)
        s, _, _ = self.feed(frame, 10.0, 11.0)
        self.assertEqual(s.opened, {5})
        self.assertEqual(s.phase, OPENING)

    def test_brief_colorful_interruption_after_arming_still_opens(self):
        ev_empty = Evidence(self.empty_frame(5), self.grid)
        ev_hero = Evidence(self.hero_frame(5), self.grid)
        s = self.s

        def feed_ev(evid, t0, t1):
            occ = evid.occupancy()
            t = t0
            while t <= t1 + 1e-9:
                s.t = t
                s._update_openings(occ, evid)
                t += 0.05

        feed_ev(ev_empty, 10.0, 10.15)      # копим 0.15 с пустоты
        self.assertNotIn(5, s.opened)
        feed_ev(ev_hero, 10.20, 10.30)      # 0.10 с цветной герой — пустота тает
        self.assertNotIn(5, s.opened)
        feed_ev(ev_empty, 10.35, 10.80)     # снова пусто — ящик открыт
        self.assertEqual(s.opened, {5})

    def test_reclosed_slot_is_dropped_and_returns_to_picks(self):
        s = self.s
        s.labels[5] = HEART
        self.assertIn(5, s.result().picks)
        self.feed(self.empty_frame(5), 10.0, 10.6)
        self.assertEqual(s.opened, {5})
        self.assertNotIn(5, s.result().picks)
        labels = list(s.labels)
        content = list(s.decoder.content)

        self.feed(self.intact_frame(), 10.65, 11.8)   # ящик снова стоит (> OPEN_CLOSE_S)
        self.assertNotIn(5, s.opened)
        self.assertFalse(s.decoder.excluded[5])
        self.assertIn(5, s.result().picks)
        self.assertEqual(s.labels, labels)
        self.assertEqual(s.decoder.content, content)
        self.assertTrue(any('снова закрыт' in txt for _, txt in s.log))

    def test_flash_and_black_frames_are_ignored(self):
        self.feed(self.flash_frame(), 10.0, 11.0)
        self.assertEqual(self.s.opened, set())      # белая вспышка — не открытия
        self.feed(np.zeros((self.grid.h, self.grid.w, 3), np.uint8), 11.05, 12.0)
        self.assertEqual(self.s.opened, set())      # чёрный кадр/затемнение — не открытия
        self.assertFalse(self.s.finished)
        self.feed(self.empty_frame(5), 12.05, 12.8)
        self.assertEqual(self.s.opened, {5})

    def test_session_update_path_uses_evidence(self):
        s = make_settled()
        hero = self.hero_frame(5)
        for i in range(21):                 # 1 с героя перед целым ящиком 5
            s.update(hero, 10.0 + i * 0.05)
        self.assertEqual(s.opened, set())
        self.assertEqual(s.phase, SETTLED)
        empty3 = self.empty_frame(3)
        for i in range(21):                 # 1 с пустого тёмного пьедестала 3
            s.update(empty3, 11.05 + i * 0.05)
        self.assertEqual(s.opened, {3})
        self.assertEqual(s.phase, OPENING)


if __name__ == '__main__':
    unittest.main()
