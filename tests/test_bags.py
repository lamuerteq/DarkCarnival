"""Regression tests for multi-bag overlays, rankings and recorded positions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from darkcarnival import config, launcher, main, overlay, recorder
from darkcarnival.crate_tracker import TrackerState
from darkcarnival.session import Session, SHUFFLE, SETTLED, REVEAL, DROP, OPENING
from darkcarnival.vision import BIG, HEART, OTHER, Grid


class BagTests(unittest.TestCase):
    def setUp(self):
        cfg = dict(config.default_config(), marker_mode='loot', lock_mouse=False)
        self.grid = Grid.from_config(cfg, 1280, 720)
        self.s = Session(self.grid, cfg, simulate=True)
        self.s._new_game([HEART] + [BIG]*12 + [OTHER]*11, 1.0,
                         [1., .1, .85, .99, .9, .91] + [.5]*18)
        self.s.preview = list(self.s.labels)
        self.s.phase = SETTLED

    def marks(self, mode='bags'):
        return overlay.marker_specs(self.s.result(), main.field_positions(self.s), mode)

    def test_all_bags_while_moving_and_at_rest(self):
        for phase in (REVEAL, DROP, SHUFFLE, SETTLED, OPENING):
            self.s.phase = phase
            self.assertEqual(len(self.marks('loot')), 13)
            self.assertEqual([m['slot'] for m in self.marks()], list(range(1,13)))
            self.assertEqual([m['slot'] for m in self.marks('heart')], [0])

    def test_priority_excludes_weak_and_opened_slots(self):
        self.assertEqual(self.s.result().picks, [3, 5, 4])
        self.assertEqual({m['pick']:m['slot'] for m in self.marks() if m['pick']},
                         {1:3, 2:5, 3:4})
        self.s.opened.update([3,4])
        self.assertEqual(self.s.result().picks, [5,2])
        self.assertEqual(len(self.marks()), 10)
        self.s.opened.update([2,5])
        self.assertFalse(self.s.result().picks)
        self.assertTrue(all(m['low_conf'] for m in self.marks()))

    def test_heart_not_required_and_no_empty_fallback(self):
        self.s.labels[0] = OTHER
        self.assertEqual(len(self.marks('loot')), 12)
        self.s.opened.update(range(1,13))
        self.assertFalse(self.marks('loot'))

    def test_missing_bags_projected_only_with_sufficient_support(self):
        points = {k:p for k,p in enumerate(self.grid.slots) if k>=8}
        state = TrackerState(points, {}, len(points), np.eye(3))
        new = main.restore_loot(state,self.grid,self.s.labels,{1,2})
        self.assertEqual(set(new.points), set(range(24))-{1,2})
        self.assertEqual(state.count, 16)
        self.assertEqual(len(state.points), 16)
        poor = TrackerState(dict(list(points.items())[:15]),{},15,np.eye(3))
        self.assertIs(main.restore_loot(poor,self.grid,self.s.labels,set()),poor)

    def test_recorded_bag_follows_trajectory(self):
        self.s.phase = SHUFFLE
        self.s.decoder.in_burst = True
        self.s.decoder.motion = {2:(640, 360)}
        meta = recorder.summary(self.s, self.s.result(), (0,0,1280,720))
        self.assertEqual(len(meta['bags']),12)
        self.assertEqual(meta['bags'][1]['point'],[.5,.5])
        self.assertEqual(meta['bags'][1]['confidence'],.85)

    def test_incident_for_missing_bags_without_heart_alert(self):
        self.s.phase = SHUFFLE
        self.s.cfg['marker_mode'] = 'bags'
        self.s.labels[0] = self.s.labels[1] = OTHER
        with tempfile.TemporaryDirectory() as tmp:
            rec = recorder.Recorder(Path(tmp))
            with patch.object(rec,'incident') as flag:
                rec.observe(np.zeros((720,1280,3),np.uint8),self.s,self.s.result(),60,'test')
                self.assertEqual(flag.call_count,1)
                self.assertIn('500',flag.call_args.args[0])

    def test_saved_bags_only_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'studio.json'
            self.assertEqual(launcher.settings(p)['marker_mode'],'loot')
            p.write_text('{"marker_mode":"bags"}')
            self.assertEqual(launcher.settings(p)['marker_mode'],'bags')
