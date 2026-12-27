"""Regression tests for heart-only mode, motion, capture gaps and the Windows UI."""
from pathlib import Path
import io
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
import tkinter as tk

import cv2
import numpy as np
from darkcarnival import config, launcher, main, overlay, trigger, ui
from darkcarnival.crate_tracker import TrackerState
from darkcarnival.session import Session, REVEAL, DROP, SHUFFLE, SETTLED
from darkcarnival.shuffle import S_FINE
from darkcarnival.vision import Grid, HEART, BIG, OTHER, Evidence


class HeartTests(unittest.TestCase):
    def setUp(self):
        self.grid = Grid.from_config(config.default_config(), 1440, 810)
        self.session = Session(self.grid, simulate=True)
        self.labels = [HEART, BIG] + [OTHER]*22
        self.session._new_game(self.labels, 1.0)
        self.session.phase = SHUFFLE

    def markers(self, mode='heart'):
        return overlay.marker_specs(self.session.result(), main.field_positions(self.session), mode)

    def test_heart_only_for_every_phase(self):
        self.session.preview = self.labels
        for phase in (REVEAL, DROP, SHUFFLE, SETTLED):
            with self.subTest(phase=phase):
                self.session.phase = phase
                self.assertEqual([m['kind'] for m in self.markers()], ['heart'])
                self.assertEqual([m['kind'] for m in self.markers('loot')], ['heart','big'])
                self.assertEqual(len(self.markers('all')), 24)
                self.assertEqual(ui.view(self.session.result())[0][0], HEART)

    def test_missing_or_opened_heart_does_not_fall_back_to_all_boxes(self):
        self.session.phase = SETTLED
        self.session.opened.add(0)
        self.assertEqual(self.markers(), [])
        self.session.opened.clear()
        self.session.labels[0] = OTHER
        self.assertEqual(self.markers(), [])

    def test_selection_after_missing_wave_suppresses_stale_answer(self):
        self.session.phase = SETTLED
        self.session._selection_started = True
        self.assertFalse(self.session.result().picks)
        self.assertEqual(self.markers(), [])

    def test_focus_pause_does_not_promote_partial_swaps(self):
        s = self.session
        s.decoder.bursts = [dict(quality=1)]
        s.pause('окно Dota не в фокусе')
        self.assertFalse(s.result().has_answer)
        self.assertEqual(s.phase, SHUFFLE)
        self.assertEqual(s.result().picks, [])
        s.mark_frame_gap(8, .3)
        s.resume_after_focus(.3)
        self.assertTrue(s.result().checking_gap)
        self.assertEqual(self.markers(), [])
        s.decoder.bursts *= 7
        s.pause('готово', recover=True)
        self.assertFalse(s.result().incomplete)
        self.assertTrue(self.markers())
        s.mark_frame_gap(12, 1.)
        self.assertTrue(self.markers())

    def test_gap_inside_wave_never_shows_a_guess(self):
        s = self.session
        s.decoder.in_burst = True
        s.mark_frame_gap(8, .3)
        s.decoder.in_burst = False
        s.decoder.bursts = [dict(quality=1)] * 7
        s.pause('готово', recover=True)
        self.assertTrue(s.result().incomplete)
        self.assertEqual(s.result().picks, [])
        self.assertEqual(self.markers('loot'), [])

    def test_same_window_resize_preserves_map_and_repositions_markers(self):
        s = self.session
        s.decoder.content[0], s.decoder.content[3] = 3, 0
        s.decoder.bursts = [dict(quality=1)]
        s._recompute()
        new = Grid.from_config(config.default_config(), 1920, 1080)
        s.resize(new)
        self.assertIs(s.decoder.grid, new)
        self.assertEqual(s.result().bursts, 1)
        self.assertEqual(s.decoder.content[3], 0)
        self.assertEqual(self.markers()[0]['x'], new.slots[3,0])

    def test_calibration_uses_measurement_instead_of_predicted_positions(self):
        r = main.LiveRunner((0,0,1440,810), dict(config.default_config(),lock_mouse=False),track_crates=True)
        self.addCleanup(r.stop)
        r.watcher.stage = trigger.GAME
        s = r.session
        s._new_game(self.labels, 1.)
        s.phase = s._auto_mode = DROP
        s._auto_drop_t = 0.
        s._auto_field = Mock()
        s._auto_field.observe.return_value = (None, None)
        frame = np.zeros((810,1440,3),np.uint8)
        measured = TrackerState({}, {}, 0, None)
        with patch.object(r.tracker, 'update', return_value=measured):
            r._process_frame(frame, 2.)
        s._auto_field.observe.assert_called_once_with(frame, 2., tracker_state=measured)
        self.assertIsNot(measured, r.tracker_state)

    def test_real_pixels_centered_zoom_recovers_field_before_first_swap(self):
        frame = np.zeros((810,1440,3),np.uint8)
        slots = (self.grid.slots - (720,405)) * 0.95 + (720,405)
        for (x,y), side in zip(slots,self.grid.side):
            r = int(side*0.44)
            cv2.rectangle(frame,(int(x)-r,int(y)-r),(int(x)+r,int(y)+r),(100,100,100),-1)
        self.session.phase = DROP
        for t in [1.0, 1.1, 1.2]:
            self.session.update(frame,t)
        self.assertEqual(self.session.phase, SHUFFLE)
        self.assertGreaterEqual((Evidence(frame,self.session.grid).occupancy() > .35).sum(),22)

    def test_motion_preserves_identity_and_never_commits_a_speculative_swap(self):
        d = self.session.decoder
        d.in_burst = True
        d._vacated = np.ones(24, bool)
        d._peak = d._progress = 0
        d._crossed = False
        d._cov = np.zeros(len(d.pairs)*len(S_FINE))
        coords = []
        for i in range(3, 45):
            s = min(i/50,1-i/50)
            signal = np.zeros_like(d._cov).reshape(-1, len(S_FINE))
            for pair in [(0,1),(2,3),(4,5)]:
                signal[d.pairs.index(pair)] = np.exp(-((S_FINE-s)/0.07)**2)
            d.empty_now = d._vacated
            np.maximum(d._cov,signal.ravel(),out=d._cov)
            d._track_motion(signal.ravel())
            coords.append(self.markers()[0]['x'])
        self.assertTrue(np.all(np.diff(coords)>=0))
        self.assertGreater(len(set(coords)),15)
        self.assertGreater(coords[-1], self.grid.slots[1,0]-25)
        self.assertEqual(d.content,list(range(24)))
        self.assertEqual(self.session.labels,self.labels)

    def test_recover_occluded_heart_only_with_a_supported_transform(self):
        state = TrackerState({i:(0,0) for i in range(1,24)}, {}, 23, np.eye(3))
        restored = main.restore_heart(state,self.grid,0,set())
        self.assertEqual(restored.points[0],tuple(self.grid.slots[0]))
        self.assertNotIn(0,state.points)
        self.assertIs(main.restore_heart(state,self.grid,0,{0}),state)
        state.count = 3
        self.assertIs(main.restore_heart(state,self.grid,0,set()),state)

    def test_trigger_does_not_sum_titles_across_gap(self):
        g = trigger.GameTrigger()
        g.stage = trigger.ARMED
        with patch.object(trigger,'panel_visible',return_value=True), patch.object(
                trigger,'timer_state',return_value=trigger.TITLE):
            self.assertIsNone(g.update(None,1))
            self.assertIsNone(g.update(None,6))
            self.assertEqual(g.update(None,6.017),'start')

    def test_gui_preferences_are_separate_and_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'heart.json'
            cfg = launcher.settings(path)
            self.assertEqual((cfg['marker_mode'], cfg['display_mode']), ('loot','overlay'))
            self.assertFalse(cfg['lock_mouse'])
            path.write_text('{"marker_mode":"bad","lock_mouse":"true"}')
            self.assertEqual(launcher.settings(path),cfg)
            path.write_text('{"display_mode":"both","marker_mode":"bags"}')
            self.assertEqual(launcher.settings(path)['display_mode'], 'overlay')
            self.assertEqual(launcher.settings(path)['marker_mode'], 'bags')
            path.write_text('{"version":4,"display_mode":"both"}')
            self.assertEqual(launcher.settings(path)['display_mode'], 'overlay')

    def test_resume_on_fresh_frame_after_focus_loss_but_not_manual_pause(self):
        for manual in (True, False):
            runner = main.LiveRunner((0,0,1440,810), dict(config.default_config(),lock_mouse=False))
            runner.set_active(True)
            runner.watcher.stage = trigger.GAME
            runner.session.phase = SHUFFLE
            if manual:
                runner.toggle_pause()
            runner.set_active(False)
            runner.set_active(True)
            runner.cap = Mock()
            runner.cap.latest_with_seq.return_value = (
                np.zeros((810,1440,3),np.uint8),1,runner._active_since + .01)
            def one(frame,t):
                runner._stop.set()
                return runner.session.result()
            runner.watcher.update = one
            runner._loop()
            self.assertIsNone(runner.error)
            self.assertEqual(runner.paused,manual)
            self.assertFalse(runner.session.mouse_locked)


class DesktopTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)

    def test_hud_keeps_progress_and_drops_unconfirmed_markers(self):
        from darkcarnival.session import Result
        window = overlay.OverlayWindow(self.root)
        self.addCleanup(window.destroy)
        window.place_region((0,0,1280,720))
        window.marker_mode = 'loot'
        r = Result(phase='reveal',samples=4)
        self.assertTrue(window.render(r,None,extra='60 FPS'))
        self.assertEqual(len(window.cv.find_withtag('wave')),7)
        r = Result(phase=SETTLED, labels=[HEART,BIG,BIG]+[OTHER]*21, picks=[1], opened=[2],
                   conf=[.95]*24, bursts=7, paused=True, has_answer=True)
        st = TrackerState({0:(200,300),1:(320,300),2:(440,300)}, {},3,None)
        window.render(r,st)
        self.assertEqual(window.cv.itemcget('hud','text'), 'Выбирай ящики')
        self.assertEqual(len(window.cv.find_withtag('corner')),8)
        self.assertEqual(len(window.cv.find_withtag('badge')),1)
        r.incomplete = True
        window.render(r,st)
        self.assertFalse(window.cv.find_withtag('content'))
        self.assertEqual(window.cv.itemcget('hud','text'), 'Позиция потеряна')

    @unittest.skipUnless(overlay.IS_WIN,'Windows native styles')
    def test_show_twice_without_activation(self):
        for win in [overlay.OverlayWindow(self.root),ui.GridWindow(self.root)]:
            try:
                self.assertFalse(win.win.winfo_viewable())
                for _ in range(2):
                    win.show()
                    self.root.update()
                    self.assertTrue(win.win.winfo_viewable())
                    style = overlay._get_long(win.hwnd,overlay.GWL_EXSTYLE)
                    self.assertTrue(style & overlay.WS_EX_NOACTIVATE)
                    self.assertNotEqual(main.capture._user32().GetForegroundWindow(),win.hwnd)
                    win.hide()
            finally:
                win.destroy()

    def test_start_cancel_restart_and_stop_with_mock_capture(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config,'data_dir',return_value=tmp):
            app = launcher.Launcher(self.root)
            with patch.object(main,'_dota_window',return_value=(None,None)):
                app.toggle()
                self.assertIsNotNone(app.job)
                app.toggle()
                self.assertIsNone(app.job)
            with patch.object(main,'_dota_window',return_value=(5,(0,0,640,480))), \
                    patch.object(main.capture,'window_active',return_value=False), \
                    patch.object(main.LiveRunner,'start'), patch.object(main,'_runner_dead',return_value=False), \
                    io.TextIOWrapper(io.BytesIO(),encoding='cp1252') as stdout, patch.object(sys,'stdout',stdout):
                self.root.after(110,app.toggle)
                app.toggle()
                self.assertFalse(app.running)
                self.assertIsNone(app.stop_live)
                self.assertTrue(self.root.winfo_exists())
                self.assertEqual(app.last[0],'Трекер выключен',app.last[1])
