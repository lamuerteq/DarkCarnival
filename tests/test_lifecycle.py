"""Safety/lifecycle tests without Windows, video or GUI."""
import unittest
from unittest.mock import patch

import numpy as np

from darkcarnival import config
from darkcarnival.session import Session, IDLE, REVEAL, DROP, SHUFFLE, SETTLED, OPENING
from darkcarnival.trigger import DIGITS, TITLE
from darkcarnival.vision import Grid, BIG, HEART


class LifecycleTests(unittest.TestCase):
    def make(self, **options):
        cfg = config.default_config()
        cfg.update(options)
        s = Session(Grid.from_config(cfg, 1440, 810), cfg)
        s.t = 4.5
        s._lock()
        return s

    def settled(self):
        """Состояние сразу после подтверждения 7-й волны (авто-пауза)."""
        s = self.make(bursts_per_game=7)
        s.reveal = [HEART] + [BIG] * 23
        s.reveal_slot_conf = [1.0] * 24
        content = list(range(24))
        content[0], content[5] = content[5], content[0]
        s.decoder.content = content
        s.decoder.bursts = [dict(pairs=[(0, 1)], lonely=[], margin=0.5,
                                 quality=1) for _ in range(7)]
        s.labels = [s.reveal[c] for c in content]
        s.has_answer = True
        s.phase = SETTLED
        s.t = 10.0
        s.pause('волна 7 подтверждена', recover=True)
        return s

    def feed(self, s, occ, start, end, dt=0.05):
        """Прогнать кадры с заданной занятостью слотов (массив или функция номера)."""
        frame = np.zeros((810, 1440, 3), np.uint8)
        res = None
        t, i = start, 0
        with patch.object(s.decoder, 'update') as decode, \
                patch('darkcarnival.session.Evidence') as evidence_cls, \
                patch('darkcarnival.session.vision.start_signal', return_value=False):
            while t <= end + 1e-9:
                o = occ(i) if callable(occ) else occ
                evidence_cls.return_value.occupancy.return_value = o
                res = s.update(frame, t)
                t += dt
                i += 1
        return res, decode

    def test_f8_unlocks_and_pauses_then_resumes_without_relocking(self):
        s = self.make()
        self.assertTrue(s.mouse_locked)
        s.toggle_pause()
        self.assertFalse(s.mouse_locked)
        self.assertTrue(s.paused)
        self.assertEqual(s._unlocked_at, 4.5)
        s.toggle_pause()
        self.assertFalse(s.paused)
        self.assertFalse(s.mouse_locked)
        # Repeated _lock (e.g. IDLE -> REVEAL) must not re-lock after F8 resume.
        s._lock()
        self.assertFalse(s.mouse_locked)
        self.assertEqual(s._unlocked_at, 4.5)
        self.assertEqual(sum('мышь заблокирована' in text for _, text in s.log), 1)

    def test_f8_resume_before_reveal_does_not_relock(self):
        cfg = config.default_config()
        cfg['lock_mouse'] = True
        s = Session(Grid.from_config(cfg, 1440, 810), cfg)
        s.t = 2.1
        s.start_game('test')
        self.assertTrue(s.mouse_locked)
        s.toggle_pause()
        self.assertFalse(s.mouse_locked)
        self.assertTrue(s.paused)
        s.toggle_pause()
        self.assertFalse(s.paused)
        self.assertFalse(s.mouse_locked)
        unlocked_at = s._unlocked_at
        frame = np.zeros((810, 1440, 3), np.uint8)
        loot = (np.ones(24), np.zeros(24), np.zeros(24))
        with patch('darkcarnival.vision.loot_metrics', return_value=loot):
            s.update(frame, 4.2)
            s.update(frame, 4.5)
        self.assertEqual(s.phase, REVEAL)
        self.assertFalse(s.mouse_locked)
        self.assertEqual(s._unlocked_at, unlocked_at)
        self.assertIsNotNone(s._unlocked_at)
        self.assertEqual(sum('мышь заблокирована' in text for _, text in s.log), 1)

    def test_aborted_pre_trigger_reveal_can_lock_again(self):
        cfg = config.default_config()
        s = Session(Grid.from_config(cfg, 1440, 810), cfg)
        self.assertIsNone(s.triggered_at)
        s.t = 4.0
        s._lock()
        self.assertTrue(s.mouse_locked)
        self.assertEqual(s._lock_started, 4.0)
        s._cancel_lock('показ лута отменён')
        self.assertFalse(s.mouse_locked)
        self.assertIsNone(s._lock_started)
        self.assertIsNone(s._unlocked_at)
        s.t = 5.0
        s._lock()
        self.assertTrue(s.mouse_locked)
        self.assertEqual(s._lock_started, 5.0)
        self.assertIsNone(s._unlocked_at)
        self.assertEqual(sum('мышь заблокирована' in text for _, text in s.log), 2)

    def test_cancel_lock_after_trigger_keeps_lock_phase_started(self):
        cfg = config.default_config()
        s = Session(Grid.from_config(cfg, 1440, 810), cfg)
        s.t = 2.0
        s.start_game('timer')
        locked_at = s._lock_started
        s._cancel_lock('показ лута отменён')
        self.assertTrue(s.mouse_locked)
        self.assertEqual(s._lock_started, locked_at)
        s.toggle_pause()
        self.assertFalse(s.mouse_locked)
        s.t = 3.0
        s._lock()
        self.assertFalse(s.mouse_locked)
        self.assertEqual(sum('мышь заблокирована' in text for _, text in s.log), 1)

    def test_mouse_disabled_does_not_disable_lifecycle(self):
        s = self.make(lock_mouse=False)
        self.assertFalse(s.mouse_locked)
        s.pause('конец волн')
        self.assertEqual(s._unlocked_at, 4.5)

    def test_manual_pause_does_not_resume_on_moving_crates(self):
        s = self.make()
        s.phase = SHUFFLE
        s.decoder.bursts = [dict(quality=1)]
        s.pause('F8')
        frame = np.zeros((810, 1440, 3), np.uint8)
        with patch.object(s.decoder, 'update') as decode:
            s.update(frame, 5)
        self.assertTrue(s.paused)
        decode.assert_not_called()

    def test_timeout_and_close_fallback(self):
        s = self.make(max_mouse_lock_s=1, close_after_unlock_s=2)
        frame = np.zeros((810, 1440, 3), np.uint8)
        r = s.update(frame, 5.6)
        self.assertTrue(r.paused)
        self.assertFalse(r.mouse_locked)
        self.assertFalse(r.finished)
        self.assertTrue(s.update(frame, 7.7).finished)

    def test_quiet_gap_never_unlocks_before_configured_count(self):
        s = self.make()
        s.phase = SHUFFLE
        s.decoder.bursts = [dict(quality=1)]
        s.decoder.last_burst_end = 5
        s.t = 9
        with patch.object(s.decoder, 'update', return_value=None):
            s._update_field(None, np.ones(24))
        self.assertTrue(s.mouse_locked)
        self.assertFalse(s.paused)
        self.assertEqual(s.phase, SHUFFLE)

    def test_final_burst_end_pauses_without_keypress(self):
        s = self.make(bursts_per_game=1)
        s.phase = SHUFFLE
        s.reveal = [BIG] * 24
        s.decoder.bursts = [dict(pairs=[(0, 1)], lonely=[], margin=0.5, quality=1)]
        with patch.object(s.decoder, 'update', return_value='end'):
            s._update_field(None, np.ones(24))
        self.assertFalse(s.mouse_locked)
        self.assertTrue(s.paused)
        self.assertTrue(s.has_answer)
        self.assertEqual(s.phase, SETTLED)
        self.assertEqual(s.result().picks, [0, 1, 2])

    def test_empty_field_finishes_and_unlocks(self):
        s = self.make()
        s.labels = [BIG] * 24
        s.phase = SETTLED
        s.pause('конец волн')
        s.crates = 0
        for t in (30, 30.5, 31, 31.6):
            s.t = t
            s._update_openings(np.zeros(24))
        self.assertTrue(s.finished)
        self.assertFalse(s.mouse_locked)

    def test_focus_pause_keeps_session_paused_past_no_reveal_window(self):
        cfg = config.default_config()
        cfg['lock_mouse'] = True
        s = Session(Grid.from_config(cfg, 1440, 810), cfg)
        s.t = 0.0
        s.start_game('timer')
        self.assertTrue(s.mouse_locked)
        s.t = 1.0
        s.pause('окно Dota не в фокусе')
        self.assertTrue(s.paused)
        self.assertFalse(s.mouse_locked)
        frame = np.zeros((810, 1440, 3), np.uint8)
        zero = (np.zeros(24), np.zeros(24), np.zeros(24))
        with patch('darkcarnival.vision.loot_metrics', return_value=zero):
            r = s.update(frame, 21.0)
        self.assertFalse(s.aborted)
        self.assertTrue(s.paused)
        self.assertEqual(s.triggered_at, 0.0)
        self.assertEqual(r.phase, IDLE)
        # F8 resume: unpaused, but mouse stays unlocked (no re-lock).
        s.toggle_pause()
        self.assertFalse(s.paused)
        self.assertFalse(s.mouse_locked)
        self.assertEqual(s.triggered_at, 20.0)   # shifted by 20 s paused
        loot = (np.ones(24), np.zeros(24), np.zeros(24))
        with patch('darkcarnival.vision.loot_metrics', return_value=loot):
            for t in (21.05, 21.1, 21.15, 21.2, 21.25, 21.3):
                r = s.update(frame, t)
        self.assertEqual(s.phase, REVEAL)
        self.assertFalse(s.aborted)
        self.assertFalse(r.mouse_locked)
        self.assertFalse(s.mouse_locked)
        self.assertEqual(sum('мышь заблокирована' in text for _, text in s.log), 1)

    def test_normal_unpaused_no_reveal_aborts_false_start(self):
        cfg = config.default_config()
        cfg['lock_mouse'] = True
        s = Session(Grid.from_config(cfg, 1440, 810), cfg)
        s.t = 0.0
        s.start_game('timer')
        self.assertTrue(s.mouse_locked)
        self.assertEqual(s.triggered_at, 0.0)
        frame = np.zeros((810, 1440, 3), np.uint8)
        zero = (np.zeros(24), np.zeros(24), np.zeros(24))
        with patch('darkcarnival.vision.loot_metrics', return_value=zero):
            s.update(frame, 15.1)
        self.assertTrue(s.aborted)
        self.assertIsNone(s.triggered_at)
        self.assertFalse(s.mouse_locked)
        self.assertTrue(any('ложный старт' in text for _, text in s.log))

    def test_pause_resume_shifts_triggered_at_by_paused_time(self):
        cfg = config.default_config()
        cfg['lock_mouse'] = True
        s = Session(Grid.from_config(cfg, 1440, 810), cfg)
        s.t = 0.0
        s.start_game('timer')
        self.assertEqual(s.triggered_at, 0.0)
        s.t = 2.0
        s.pause('F8')
        # pause() is idempotent: a second pause must not move _paused_at.
        s.t = 5.0
        s.pause('F8')
        self.assertEqual(s._paused_at, 2.0)
        s.t = 12.0
        s.toggle_pause()
        self.assertFalse(s.paused)
        self.assertIsNone(s._paused_at)
        self.assertAlmostEqual(s.triggered_at, 10.0)   # 0 + (12 - 2)

    def test_settled_after_seven_waves_freezes_map_when_boxes_open(self):
        s = self.settled()
        labels = list(s.labels)
        content = list(s.decoder.content)
        occ = np.ones(24)
        occ[:4] = 0.0                       # четыре ящика открывают одновременно
        res, decode = self.feed(s, occ, 10.05, 11.2)
        decode.assert_not_called()
        self.assertEqual(s.phase, OPENING)
        self.assertTrue(s.has_answer)
        self.assertTrue(s.opened)
        self.assertEqual(s.labels, labels)
        self.assertEqual(s.decoder.content, content)
        self.assertTrue(res.has_answer)
        picks = s.result().picks
        self.assertTrue(picks)
        self.assertFalse(set(picks) & s.opened)
        self.assertEqual(picks[0], 5)       # сердце после 7 волн лежит в слоте 5
        # Повторные кадры с исчезающими ящиками не меняют замороженную карту.
        occ2 = np.ones(24)
        occ2[:8] = 0.0
        _, decode2 = self.feed(s, occ2, 11.25, 11.65)
        decode2.assert_not_called()
        self.assertEqual(s.labels, labels)
        self.assertEqual(s.decoder.content, content)
        self.assertFalse(set(s.result().picks) & s.opened)

    def test_f8_resume_after_settle_never_feeds_decoder(self):
        s = self.settled()
        labels = list(s.labels)
        content = list(s.decoder.content)
        s.t = 10.5
        s.toggle_pause()
        self.assertFalse(s.paused)

        def occupancy(i):
            o = np.ones(24)
            # сначала пустые слоты (герои/открытие), потом ящики снова видны,
            # затем устойчиво открываются четыре ящика
            if i < 4 or i >= 8:
                o[:4] = 0.0
            return o

        res, decode = self.feed(s, occupancy, 10.55, 11.8)
        decode.assert_not_called()
        self.assertTrue(s.opened)
        self.assertEqual(s.phase, OPENING)
        self.assertTrue(s.has_answer)
        self.assertEqual(s.labels, labels)
        self.assertEqual(s.decoder.content, content)
        self.assertTrue(res.has_answer)
        self.assertFalse(set(s.result().picks) & s.opened)

    def test_timer_note_after_settle_keeps_frozen_map(self):
        s = self.settled()
        labels = list(s.labels)
        content = list(s.decoder.content)
        with patch.object(s.decoder, 'update') as decode:
            s.note_timer(TITLE)
            s.note_timer(DIGITS)
            s.note_timer(DIGITS)
        self.assertTrue(s._selection_started)
        self.assertTrue(s.paused)
        self.assertTrue(s.has_answer)
        self.assertEqual(s.labels, labels)
        self.assertEqual(s.decoder.content, content)
        decode.assert_not_called()

    def test_paused_recovery_still_replays_history_before_expected_bursts(self):
        s = self.make()
        s.t = 10.0
        s._unlock('test')
        s.phase = SHUFFLE
        s.decoder.bursts = [dict(pairs=[(0, 1)], lonely=[], margin=0.5, quality=1)]
        s.decoder.in_burst = False
        s.has_answer = True
        s.paused = True
        s._paused_at = 10.0
        s._recover_after_pause = True
        s._selection_started = False
        occ = np.ones(24)
        occ[:4] = 0.0
        frame = np.zeros((810, 1440, 3), np.uint8)
        with patch.object(s, '_update_field') as field, \
                patch('darkcarnival.session.Evidence') as evidence_cls, \
                patch('darkcarnival.session.vision.start_signal', return_value=False):
            evidence_cls.return_value.occupancy.return_value = occ
            s.update(frame, 10.1)
        self.assertFalse(s.paused)
        self.assertFalse(s.has_answer)
        self.assertEqual(s.phase, SHUFFLE)
        field.assert_called_once()
        self.assertIs(field.call_args.args[0], evidence_cls.return_value)
        self.assertIs(field.call_args.args[1], occ)
        self.assertFalse(s._history)
        self.assertTrue(any('движение после паузы' in text for _, text in s.log))

    def test_reveal_loot_classes_reach_decoder_and_survive_drop_reset(self):
        s = self.make()
        labels = [BIG] * 24
        labels[9] = labels[16] = 'other'
        s._new_game(labels, 0.9, [1.0] * 24)
        self.assertEqual(s.decoder.classes, labels)
        s.phase = DROP
        s.t = 10.0
        frame = np.zeros((810, 1440, 3), np.uint8)
        with patch('darkcarnival.session.Evidence') as evidence_cls:
            evidence_cls.return_value.occupancy.return_value = np.ones(24)
            s.update(frame, 10.0)
            s.update(frame, 10.35)
        self.assertEqual(s.phase, SHUFFLE)
        self.assertEqual(s.decoder.classes, labels)

    def test_update_field_in_settled_skips_decoder_only_after_expected_bursts(self):
        s = self.settled()
        labels = list(s.labels)
        content = list(s.decoder.content)
        occ = np.ones(24)
        with patch.object(s.decoder, 'update') as decode, \
                patch.object(s, '_update_openings') as openings:
            s._update_field(None, occ)
        decode.assert_not_called()
        openings.assert_called_once_with(occ, None)
        self.assertEqual(s.labels, labels)
        self.assertEqual(s.decoder.content, content)

        # До набора ожидаемого числа волн SETTLED по-прежнему возвращается к разбору.
        s2 = self.make()
        s2.phase = SETTLED
        s2.decoder.bursts = [dict(pairs=[], quality=1)] * 3
        s2.has_answer = True
        with patch.object(s2.decoder, 'update', return_value=None) as decode2, \
                patch.object(s2, '_update_openings'):
            s2._update_field(None, occ)
        decode2.assert_called_once()

    def test_simulation_is_explicit_and_config_has_no_overlay(self):
        s = self.make()
        self.assertIn('(симуляция)', s.log[0][1])
        self.assertNotIn('show_overlay', config.default_config())
        self.assertNotIn('show_grid', config.default_config())


if __name__ == '__main__':
    unittest.main()
