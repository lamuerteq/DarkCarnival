"""Safety/lifecycle tests without Windows, video or GUI."""
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from darkcarnival import config
from darkcarnival.session import Session, IDLE, REVEAL, DROP, SHUFFLE, SETTLED, OPENING
from darkcarnival.shuffle import BurstDecoder
from darkcarnival.trigger import DIGITS, TITLE
from darkcarnival.vision import Grid, BIG, HEART, OTHER, UNKNOWN, N_SLOTS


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


# ---------------------------------------------------------------------------
# Фазовая авто-калибровка поля в Session (обычная сетка всегда пробует первой)
# ---------------------------------------------------------------------------

class _FakeRevealCal:
    handler = None
    last = None

    def __init__(self, frame_w, frame_h):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.calls = []
        type(self).last = self

    def observe(self, frame, t):
        self.calls.append(t)
        fn = type(self).handler
        return fn(t) if fn is not None else (None, None)


class _FakeFieldCal:
    handler = None
    last = None

    def __init__(self, frame_w, frame_h, tracker_base_corners=None):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.tracker_base_corners = tracker_base_corners
        self.t_drop = None
        self.calls = []
        self.tracker_states = []
        type(self).last = self

    def reset(self, t_drop=None):
        self.t_drop = t_drop

    def observe(self, frame, t, tracker_state=None):
        self.calls.append(t)
        self.tracker_states.append(tracker_state)
        fn = type(self).handler
        return fn(t) if fn is not None else (None, None)


class _FakeAcc:
    labels = None
    last = None

    def __init__(self, n_big=12, n_heart=1):
        self.n_big, self.n_heart = n_big, n_heart
        self.frames = 0
        self._rr = 0
        self._last_t = -1e9
        self.fed = []
        self.labels = list(type(self).labels or [OTHER] * N_SLOTS)
        type(self).last = self

    def sample_due(self, t):
        return True

    def feed_frame(self, frame, grid, t):
        self.frames += 1
        self._rr += 1
        self._last_t = t
        self.fed.append((t, grid))

    def classify(self, full=False):
        return list(self.labels), 0.95, [1.0] * N_SLOTS


class _Rig:
    """Управляемые входы для моков Session: лут, занятость, крышки."""

    def __init__(self):
        self.gold = np.zeros(N_SLOTS)
        self.occ = np.ones(N_SLOTS) * 0.9
        self.lids = np.zeros(0)

    def set_loot(self, k):
        self.gold = np.zeros(N_SLOTS)
        if k > 0:
            self.gold[:k] = 1.0

    def loot_metrics(self, evid):
        return self.gold.copy(), np.zeros(N_SLOTS), np.zeros(N_SLOTS)

    def detect_lids(self, frame):
        n = len(self.lids)
        return np.zeros((n, 2)), self.lids.copy(), np.zeros(n, bool)


class AutoCalibrationSessionTests(unittest.TestCase):
    FRAME = np.zeros((810, 1440, 3), np.uint8)

    def setUp(self):
        self.cfg = config.default_config()
        self.base = Grid.from_config(self.cfg, 1440, 810)
        self.g_rev = Grid([(520, 180), (1140, 175), (430, 560), (1290, 555)], 1440, 810)
        self.g_field = Grid([(418, 117), (1060, 119), (282, 467), (1213, 477)], 1440, 810)
        self.g_field2 = Grid([(448, 117), (1090, 119), (312, 467), (1243, 477)], 1440, 810)
        self.reveal_labels = [OTHER] * N_SLOTS
        self.reveal_labels[4] = HEART
        for k in (1, 3, 6, 7, 10, 12, 15, 17, 21, 22):
            self.reveal_labels[k] = BIG
        self.rev_info = {'inl': 22, 'rms': 3.0, 'drift': 1.0, 'n_piles': 22}
        self.field_info = {'source': 'lids', 'inl': 22, 'rms': 2.9, 'n': 3,
                           'span': 0.5, 'scatter': 0.4}
        self.field_info2 = {'source': 'tracker', 'count': 23, 'n': 3,
                            'span': 0.5, 'scatter': 0.3}
        _FakeRevealCal.handler = None
        _FakeRevealCal.last = None
        _FakeFieldCal.handler = None
        _FakeFieldCal.last = None
        _FakeAcc.labels = self.reveal_labels
        _FakeAcc.last = None

    def tearDown(self):
        _FakeRevealCal.handler = None
        _FakeFieldCal.handler = None

    @contextmanager
    def patched(self):
        self.rig = _Rig()
        inst = Mock()
        inst.occupancy.side_effect = lambda: self.rig.occ
        inst.box_mean.side_effect = lambda pts, half: np.zeros(len(pts))
        self.ev_cls = Mock(return_value=inst)
        self.ev_inst = inst
        with patch('darkcarnival.session.Evidence', self.ev_cls), \
                patch('darkcarnival.session.vision.loot_metrics', side_effect=self.rig.loot_metrics), \
                patch('darkcarnival.session.calibration.detect_lids', side_effect=self.rig.detect_lids), \
                patch('darkcarnival.session.calibration.RevealCalibrator', _FakeRevealCal), \
                patch('darkcarnival.session.calibration.FieldCalibrator', _FakeFieldCal), \
                patch('darkcarnival.session.LootAccumulator', _FakeAcc), \
                patch('darkcarnival.session.vision.start_signal', return_value=False):
            yield

    def _occ_many(self):
        """Много «ящиков» на сетке конфига: обычный путь не входит в REVEAL."""
        occ = np.zeros(N_SLOTS)
        occ[:16] = 0.9
        return occ

    def _step(self, s, t, occ=None, loot_k=None, lids_n=0, tracker_state=None):
        if occ is not None:
            self.rig.occ = occ
        if loot_k is not None:
            self.rig.set_loot(loot_k)
        self.rig.lids = np.full(lids_n, 30.0)
        return s.update(self.FRAME, float(t), tracker_state=tracker_state)

    def _reach_auto_reveal(self, s, lock_t=3.3):
        occ = self._occ_many()
        for t in (0.25, 1.0, 2.0, 2.25):
            self._step(s, t, occ=occ, loot_k=24)
        self.assertIsNone(_FakeRevealCal.last)             # до 2.5 с проб нет
        self._step(s, 2.5, occ=occ, loot_k=24)             # проба №1 (ещё без замка)
        self.assertIsNotNone(_FakeRevealCal.last)
        self.assertEqual(s.phase, IDLE)
        self._step(s, 3.0, occ=occ, loot_k=24)
        self._step(s, lock_t, occ=occ, loot_k=24)          # калибратор отдаёт сетку
        self.assertEqual(s.phase, REVEAL)
        self.assertEqual(s._auto_mode, 'reveal')
        self.assertIs(s.grid, self.g_rev)

    def _reach_auto_drop(self, s, drop_t=3.88):
        """После _reach_auto_reveal: накопить выборки и уронить ящики."""
        occ = self._occ_many()
        for i in range(8):
            self._step(s, 3.35 + 0.05 * i, occ=occ, loot_k=24)
        acc = _FakeAcc.last
        self.assertIsNotNone(acc)
        self.assertEqual(acc.frames, 8)
        self.assertTrue(all(g is self.g_rev for _t, g in acc.fed))
        # лут пропал, крышек много -> падение через AUTO_DROP_LIDS_S (0.10 с)
        self._step(s, 3.75, occ=occ, loot_k=3, lids_n=20)
        self.assertEqual(s.phase, REVEAL)
        self._step(s, 3.80, occ=occ, loot_k=3, lids_n=20)
        self._step(s, drop_t, occ=occ, loot_k=3, lids_n=20)
        self.assertEqual(s.phase, DROP)
        return occ, acc

    def test_auto_flow_reveal_drop_field_and_refine(self):
        _FakeRevealCal.handler = lambda t: ((self.g_rev, dict(self.rev_info))
                                            if t >= 3.3 else (None, None))
        _FakeFieldCal.handler = lambda t: ((self.g_field, dict(self.field_info))
                                           if t >= 4.4 else (None, None))
        with self.patched():
            s = Session(self.base, self.cfg)
            s.t = 0.0
            s.start_game('timer')
            self._reach_auto_reveal(s)
            self.assertIn('авто-сетка показа', '\n'.join(x for _t, x in s.log))
            self.assertFalse(s._config_route_ok)
            occ, acc = self._reach_auto_drop(s)
            self.assertEqual(s._auto_mode, 'drop')
            self.assertEqual(s.reveal, self.reveal_labels)
            self.assertEqual(s.labels, self.reveal_labels)
            self.assertEqual(s.decoder.classes, self.reveal_labels)
            field_cal = _FakeFieldCal.last
            self.assertIsNotNone(field_cal)
            self.assertAlmostEqual(field_cal.t_drop, 3.88)
            self.assertIs(field_cal.tracker_base_corners, self.base.corners)
            # поле: сначала тишина, трекер пробрасывается в калибратор
            ts = SimpleNamespace(count=23, homography=np.eye(3))
            self._step(s, 4.0, occ=occ, loot_k=3, tracker_state=ts)
            self.assertEqual(s.phase, DROP)
            self._step(s, 4.4, occ=occ, loot_k=3, tracker_state=ts)
            self.assertIs(field_cal.tracker_states[-1], ts)
            self.assertEqual(s.phase, SHUFFLE)
            self.assertEqual(s._auto_mode, 'shuffle')
            self.assertIs(s.grid, self.g_field)
            self.assertIs(s.decoder.grid, self.g_field)
            self.assertEqual(s.decoder.content, list(range(N_SLOTS)))
            self.assertEqual(s.decoder.bursts, [])
            self.assertEqual(s.labels, self.reveal_labels)
            self.assertEqual(s.decoder.classes, self.reveal_labels)
            self.assertFalse(s._auto_late_lock)
            fresh = BurstDecoder(self.g_field)
            self.assertEqual(s.decoder.pairs, fresh.pairs)
            np.testing.assert_allclose(s.decoder._q1, fresh._q1)
            np.testing.assert_allclose(s.decoder._h2, fresh._h2)
            text = '\n'.join(x for _t, x in s.log)
            self.assertIn('авто-сетка поля', text)
            # уточнение сетки до первой волны: устойчивая сетка со сдвигом > 6 px
            _FakeFieldCal.handler = lambda t: ((self.g_field2, dict(self.field_info2))
                                               if 4.7 <= t < 4.8 else (None, None))
            occ_full = np.ones(N_SLOTS) * 0.9
            self._step(s, 4.6, occ=occ_full, loot_k=3)
            self.assertIs(s.grid, self.g_field)
            self.ev_cls.reset_mock()
            with patch.object(s.decoder, 'update', wraps=s.decoder.update) as upd:
                self._step(s, 4.7, occ=occ_full, loot_k=3)
            self.assertEqual(s.phase, SHUFFLE)
            self.assertIs(s.grid, self.g_field2)
            self.assertIs(s.decoder.grid, self.g_field2)
            self.assertEqual(s.labels, self.reveal_labels)
            self.assertEqual(s.decoder.content, list(range(N_SLOTS)))
            # улики пересчитаны под новую сетку до подачи в декодер
            self.assertEqual([c.args[1] for c in self.ev_cls.call_args_list],
                             [self.g_field, self.g_field2])
            upd.assert_called_once()
            self.assertIs(upd.call_args.args[0], self.ev_inst)
            self.assertIn('авто-сетка поля уточнена',
                          '\n'.join(x for _t, x in s.log))
            fresh2 = BurstDecoder(self.g_field2)
            np.testing.assert_allclose(s.decoder._idx1[-1], fresh2._idx1[-1])

    def test_auto_probe_waits_for_delay_and_requires_config_failure_hint(self):
        _FakeRevealCal.handler = lambda t: (self.g_rev, dict(self.rev_info))
        with self.patched():
            s = Session(self.base, self.cfg)
            s.t = 0.0
            s.start_game('timer')
            occ = self._occ_many()
            # без видимого лута на сетке конфига проба не запускается
            for t in (0.5, 1.5, 2.5, 3.0):
                self._step(s, t, occ=occ, loot_k=0)
            self.assertIsNone(_FakeRevealCal.last)
            self.assertEqual(s.phase, IDLE)
            # лут появился, но окно 0.5 с и задержка 2.5 с от старта ещё не вышли
            self._step(s, 3.2, occ=occ, loot_k=24)
            self._step(s, 3.4, occ=occ, loot_k=24)
            self.assertIsNone(_FakeRevealCal.last)
            self._step(s, 3.7, occ=occ, loot_k=24)         # fail 0.5 с, delay 3.7 с
            self.assertIsNotNone(_FakeRevealCal.last)
            self.assertEqual(s.phase, REVEAL)
            self.assertEqual(s._auto_mode, 'reveal')
            # выключатель авто-калибровки в cfg
            _FakeRevealCal.last = None
        with self.patched():
            cfg = dict(self.cfg, auto_calibrate=False)
            s2 = Session(self.base, cfg)
            s2.t = 0.0
            s2.start_game('timer')
            for t in (0.5, 2.5, 3.2, 4.0):
                self._step(s2, t, occ=occ, loot_k=24)
            self.assertIsNone(_FakeRevealCal.last)
            self.assertEqual(s2.phase, IDLE)

    def test_config_grid_first_stock_reveal_never_instantiates_auto(self):
        _FakeRevealCal.handler = lambda t: (self.g_rev, dict(self.rev_info))
        with self.patched():
            s = Session(self.base, self.cfg)
            s.t = 0.0
            s.start_game('timer')
            occ = np.zeros(N_SLOTS)                        # ящиков нет
            self._step(s, 0.05, occ=occ, loot_k=24)
            self._step(s, 0.10, occ=occ, loot_k=24)
            self._step(s, 0.20, occ=occ, loot_k=24)        # 0.15 с ok -> обычный REVEAL
            self.assertEqual(s.phase, REVEAL)
            self.assertIs(s.grid, self.base)
            self.assertIs(s.decoder.grid, self.base)
            self.assertTrue(s._config_route_ok)
            self.assertIsNone(s._auto_reveal_cal)
            self.assertIsNone(_FakeRevealCal.last)
            self.assertEqual(s._auto_mode, None)
            self.assertIn('лут виден на 24 слотах', '\n'.join(x for _t, x in s.log))
            # даже если обычный показ отменился — авто в этой игре уже не включаем
            self._step(s, 0.30, occ=occ, loot_k=0)
            self._step(s, 1.90, occ=occ, loot_k=0)         # 1.6 с без лута -> IDLE
            self.assertEqual(s.phase, IDLE)
            for t in (2.6, 3.0, 3.6, 4.0):
                self._step(s, t, occ=self._occ_many(), loot_k=24)
            self.assertIsNone(_FakeRevealCal.last)
            self.assertEqual(s.phase, IDLE)

    def test_auto_reveal_lost_returns_to_idle_and_can_relock(self):
        _FakeRevealCal.handler = lambda t: ((self.g_rev, dict(self.rev_info))
                                            if t >= 3.3 else (None, None))
        with self.patched():
            s = Session(self.base, self.cfg)
            s.t = 0.0
            s.start_game('timer')
            self._reach_auto_reveal(s)
            # лут пропал, крышек нет -> через REVEAL_LOST_S возвращаемся в IDLE
            self._step(s, 3.4, occ=self._occ_many(), loot_k=0, lids_n=0)
            self._step(s, 4.95, occ=self._occ_many(), loot_k=0, lids_n=0)
            self.assertEqual(s.phase, IDLE)
            self.assertIs(s.grid, self.base)
            self.assertIs(s.decoder.grid, self.base)
            self.assertEqual(s.reveal, [UNKNOWN] * N_SLOTS)
            self.assertEqual(s.labels, [UNKNOWN] * N_SLOTS)
            self.assertIsNone(s._auto_mode)
            self.assertFalse(s._config_route_ok)           # можно попробовать ещё раз
            self.assertEqual(s._auto_reveal_locks, 1)
            self.assertTrue(s.mouse_locked)                # блокировка не снята (старт по таймеру)
            # повторная калибровка: снова нужен fail >= 0.5 с
            self._step(s, 5.1, occ=self._occ_many(), loot_k=24)
            self._step(s, 5.5, occ=self._occ_many(), loot_k=24)
            self.assertEqual(s.phase, IDLE)
            self._step(s, 5.7, occ=self._occ_many(), loot_k=24)
            self.assertEqual(s.phase, REVEAL)
            self.assertEqual(s._auto_mode, 'reveal')
            self.assertEqual(s._auto_reveal_locks, 2)
            # второй провал подряд исчерпывает лимит попыток
            self._step(s, 5.8, occ=self._occ_many(), loot_k=0, lids_n=0)
            self._step(s, 7.4, occ=self._occ_many(), loot_k=0, lids_n=0)
            self.assertEqual(s.phase, IDLE)
            self.assertTrue(s._config_route_ok)
            n_calls = len(_FakeRevealCal.last.calls)
            for t in (8.0, 8.5):
                self._step(s, t, occ=self._occ_many(), loot_k=24)
            self.assertEqual(len(_FakeRevealCal.last.calls), n_calls)

    def test_auto_drop_timeout_falls_back_to_base_grid(self):
        _FakeRevealCal.handler = lambda t: ((self.g_rev, dict(self.rev_info))
                                            if t >= 3.3 else (None, None))
        _FakeFieldCal.handler = lambda t: (None, None)     # поле так и не заперлось
        with self.patched():
            s = Session(self.base, self.cfg)
            s.t = 0.0
            s.start_game('timer')
            self._reach_auto_reveal(s)
            occ, _acc = self._reach_auto_drop(s)
            self._step(s, 3.88 + 9.0, occ=occ, loot_k=3)   # ещё ждём
            self.assertEqual(s.phase, DROP)
            self._step(s, 3.88 + 10.5, occ=occ, loot_k=3)  # таймаут -> откат
            self.assertEqual(s.phase, IDLE)
            self.assertIs(s.grid, self.base)
            self.assertIs(s.decoder.grid, self.base)
            self.assertEqual(s.reveal, [UNKNOWN] * N_SLOTS)
            self.assertEqual(s.labels, [UNKNOWN] * N_SLOTS)
            self.assertIsNone(s._auto_mode)
            self.assertIsNone(s._auto_field)
            self.assertIsNone(s.decoder.classes)
            self.assertTrue(s._config_route_ok)
            self.assertTrue(s.mouse_locked)                # triggered_at не даёт отменить блокировку
            self.assertIn('возврат к обычной сетке', '\n'.join(x for _t, x in s.log))
            n_calls = len(_FakeRevealCal.last.calls)
            for t in (15.0, 16.0, 17.0):
                self._step(s, t, occ=self._occ_many(), loot_k=24)
            self.assertEqual(len(_FakeRevealCal.last.calls), n_calls)
            self.assertEqual(s.phase, IDLE)

    def test_auto_late_field_lock_flags_all_slots_uncertain(self):
        _FakeRevealCal.handler = lambda t: ((self.g_rev, dict(self.rev_info))
                                            if t >= 3.3 else (None, None))
        lock_t = 3.88 + 3.0                                # позже AUTO_LATE_LOCK_S (2.5 с)
        _FakeFieldCal.handler = lambda t: ((self.g_field, dict(self.field_info))
                                           if t >= lock_t else (None, None))
        with self.patched():
            s = Session(self.base, self.cfg)
            s.t = 0.0
            s.start_game('timer')
            self._reach_auto_reveal(s)
            occ, _acc = self._reach_auto_drop(s)
            self._step(s, 4.0, occ=occ, loot_k=3)
            self.assertEqual(s.phase, DROP)
            self._step(s, lock_t, occ=occ, loot_k=3)
            self.assertEqual(s.phase, SHUFFLE)
            self.assertTrue(s._auto_late_lock)
            self.assertTrue(np.all(s.decoder.slot_conf <= 0.5 + 1e-9))
            self.assertTrue(all(c < 0.6 for c in s.slot_conf()))
            self.assertIn('ранние волны могли быть пропущены',
                          '\n'.join(x for _t, x in s.log))
            # уточнение сетки не сбрасывает флаг уверенности
            _FakeFieldCal.handler = lambda t: ((self.g_field2, dict(self.field_info2))
                                               if 7.1 <= t < 7.2 else (None, None))
            self._step(s, 7.1, occ=np.ones(N_SLOTS) * 0.9, loot_k=3)
            self.assertIs(s.grid, self.g_field2)
            self.assertTrue(np.all(s.decoder.slot_conf <= 0.5 + 1e-9))

    def test_pause_during_auto_drop_shifts_timeout_window(self):
        _FakeRevealCal.handler = lambda t: ((self.g_rev, dict(self.rev_info))
                                            if t >= 3.3 else (None, None))
        _FakeFieldCal.handler = lambda t: ((self.g_field, dict(self.field_info))
                                           if t >= 20.1 else (None, None))
        with self.patched():
            s = Session(self.base, self.cfg)
            s.t = 0.0
            s.start_game('timer')
            self._reach_auto_reveal(s)
            occ, _acc = self._reach_auto_drop(s)
            self._step(s, 4.0, occ=occ, loot_k=3)
            self.assertEqual(s.phase, DROP)
            s.pause('F8')
            self.assertTrue(s.paused)
            self.assertFalse(s.mouse_locked)
            n_field_calls = len(_FakeFieldCal.last.calls)
            self._step(s, 4.1, occ=occ, loot_k=3)          # на паузе калибратор не зовём
            self.assertEqual(len(_FakeFieldCal.last.calls), n_field_calls)
            s.t = 20.0
            s.toggle_pause()
            self.assertFalse(s.paused)
            self.assertAlmostEqual(s._auto_drop_t, 3.88 + 16.0)
            self._step(s, 20.1, occ=occ, loot_k=3)
            self.assertEqual(s.phase, SHUFFLE)             # не таймаут: окно сдвинуто паузой
            self.assertIs(s.grid, self.g_field)
            self.assertFalse(s._auto_late_lock)


if __name__ == '__main__':
    unittest.main()
