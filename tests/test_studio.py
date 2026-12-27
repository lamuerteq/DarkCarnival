"""Offline Studio regression tests. No live capture or writes to user settings."""
import json
from pathlib import Path
import tempfile
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from darkcarnival import config, launcher, overlay, recorder, replays
from darkcarnival.session import Session, SHUFFLE
from darkcarnival.vision import Grid, HEART


def session():
    return Session(Grid.from_config(config.default_config(), 1280, 720), simulate=True)


class Tracking(unittest.TestCase):
    def test_recover_only_unique_occlusion(self):
        d = session().decoder
        d._side_min = np.zeros((2, len(d.pairs), 10))
        d._side_max = d._side_min.copy()
        d._vacated = np.ones(24, bool)
        d._covered[17] = True
        n = d.pairs.index((16, 17))
        d._side_max[0, n] = .5
        self.assertEqual(d._occluded_edges(set(range(16)), 1), [n])
        self.assertFalse(d._occluded_edges(set(range(15)), 1))
        d._side_max[1, d.pairs.index((17, 23))] = .45
        self.assertFalse(d._occluded_edges(set(range(16)), 1))

    def test_interpolate_then_snap(self):
        m = overlay.MarkerMotion()
        r = SimpleNamespace(in_burst=True, bursts=1, t=0)
        def x(t, goal):
            specs = [dict(x=goal, y=30, half=12, kind=HEART, slot=4)]
            return m.apply(specs, r, t)[0]['x']
        self.assertEqual(x(0, 30), 30)
        r.t = .04
        self.assertEqual(x(.04, 60), 30)
        self.assertAlmostEqual(x(.06, 60), 45)
        self.assertEqual(x(.09, 60), 60)
        r.paused = True
        self.assertEqual(x(.10, 40), 40)
        self.assertFalse(m.targets)

    def test_project_slots_and_opened(self):
        s = session()
        s.phase = SHUFFLE
        for k in range(24):
            s.labels[k] = HEART
            p = recorder.summary(s, s.result(), s.grid.roi)
            self.assertEqual(replays.slot_at(p['corners'], *p['heart']), k)
            s.opened.add(k)
            self.assertIsNone(recorder.summary(s, s.result(), s.grid.roi)['heart'])
            s.labels[k] = 'unknown'


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        stub = patch.object(config, 'data_dir', return_value=tmp.name)
        stub.start()
        self.addCleanup(stub.stop)
        self.s = session()
        self.r = recorder.Recorder()
        self.addCleanup(self.r.close)
        self.frame = np.zeros((720, 1280, 3), np.uint8)

    def observe(self, t):
        self.s.t = t
        self.r.observe(self.frame, self.s, self.s.result(), 30., 'offline')

    def make_clip(self):
        self.s.phase = SHUFFLE
        self.s.labels[7] = HEART
        for t in (0, .1, .2, .6, 1.):
            self.observe(t)
        self.r.close()
        self.assertIsNone(self.r.error)
        self.assertEqual(len(list(recorder.library().glob('*/replay.avi'))), 1)
        return self.r.saved / 'replay.avi'

    def test_live_settings(self):
        cfg = launcher.settings(self.tmp / 'missing.json')
        self.assertTrue(cfg['record_errors'])
        self.assertEqual(cfg['marker_mode'], 'loot')
        self.assertFalse(cfg['lock_mouse'])
        p = self.tmp / 'prefs.json'
        p.write_text('{"record_errors":false}')
        self.assertFalse(launcher.settings(p)['record_errors'])

    def test_window_and_idle(self):
        self.observe(0)
        self.assertFalse(self.r.ring)
        self.s.phase = SHUFFLE
        self.s.labels[1] = HEART
        for i in range(300):
            self.observe(i/30)
        self.assertEqual(len(self.r.ring), 96)
        self.assertGreaterEqual(self.r.ring[0][0]['t'], 2)
        self.assertIsNone(self.r.thread)

    def test_missing_heart(self):
        self.s.phase = SHUFFLE
        self.observe(.1)
        self.r.close()
        self.assertEqual(replays.load_json(self.r.saved/'events.json')['reason'], 'Сердце не распознано')

    def test_limit(self):
        with patch.object(recorder, 'MAX_BYTES', 0):
            self.s.phase = SHUFFLE
            self.observe(.1)
            self.r.close()
        self.assertIn('Архив заполнен', self.r.error)
        self.assertIsNone(self.r.saved)

    def test_capture_gap_and_consistent_metadata(self):
        path = self.make_clip()
        data = replays.load_json(path.with_name('events.json'))
        self.assertEqual(data['reason'], 'Пропуск кадров')
        self.assertEqual(len(data['frames']), 4)
        cap = cv2.VideoCapture(str(path))
        try:
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 4)
            self.assertEqual(cap.read()[1].shape, (450, 800, 3))
        finally:
            cap.release()
        analysis = replays.Analysis(path)
        analysis.run()
        self.assertIsNone(analysis.error)
        self.assertEqual(len(analysis.frames), 4)

    def test_editor_roundtrip_and_export(self):
        path = self.make_clip()
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        self.addCleanup(root.destroy)
        app = launcher.Launcher(root)
        d = replays.ReplayDesk(app.c,lambda _: None)
        self.addCleanup(d.close)
        d.open(path)
        d.step(1)
        p = SimpleNamespace(x=346, y=322)
        self.assertEqual(d.types[d.tool][0], 'gold')
        d.select(0)
        d.mark(p)
        d.mark(p)
        self.assertEqual(len(d.marks['1']), 1)
        d.select(1)
        d.mark(p)
        d.undo()
        d.library()
        d.open(path)
        d.next_mark()
        self.assertEqual(d.i, 1)
        self.assertEqual(d.marks['1'][0]['type'], 'heart')
        self.assertEqual(d.marks['1'][0]['y'], .5)
        d.cycle()
        d.toggle()
        self.assertIsNotNone(d.job)
        d.seek(SimpleNamespace(x=666))
        self.assertIsNone(d.job)
        self.assertEqual(d.i, 3)
        d.analyze()
        self.assertFalse(d.show_auto)
        export = self.tmp / 'out.json'
        with patch.object(replays.filedialog, 'asksaveasfilename', return_value=str(export)):
            d.export()
        data = json.loads(export.read_text(encoding='utf8'))
        self.assertEqual(data['predictions']['1']['slot'], 7)
        d.close()
        self.assertFalse(d.bindings)
        self.assertIsNone(d.cap)
