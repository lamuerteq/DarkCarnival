import json
from pathlib import Path
import tempfile
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from darkcarnival import config, hotkeys, launcher, learning, telemetry, vision
from darkcarnival.registration import Registration
from darkcarnival.session import Result


class BindTests(unittest.TestCase):
    def test_chord_conflict_and_permanent_release(self):
        keys = hotkeys.validate(dict(hotkeys.DEFAULTS,record=' shift + ctrl + f12 ',pause='Home'))
        self.assertEqual(keys['record'],'Ctrl+Shift+F12')
        with self.assertRaisesRegex(ValueError,'конфликт'):
            hotkeys.validate(dict(keys,overlay='Ctrl+Shift+F12'))
        with self.assertRaisesRegex(ValueError,'F8'):
            hotkeys.validate(dict(keys,bags='Ctrl+F8'))
        with self.assertRaisesRegex(ValueError,'пауза|Пауза'):
            hotkeys.validate(dict(keys,pause='Ctrl+Home'))
        edges = hotkeys.Edges(keys)
        press = {0x11,0x10,hotkeys.KEYS['F12']}
        self.assertEqual(edges.poll(press.__contains__,True),{'record'})
        self.assertEqual(edges.poll(press.__contains__,True),set())
        press.clear()
        edges.poll(press.__contains__,False)
        press.add(hotkeys.KEYS['F8'])
        self.assertEqual(edges.poll(press.__contains__,True),{'pause'})

    def test_key_without_required_modifier_does_not_trigger(self):
        keys = hotkeys.Edges(dict(hotkeys.DEFAULTS,overlay='Ctrl+F5'))
        held = {hotkeys.KEYS['F5']}
        keys.poll(held.__contains__,False)
        self.assertEqual(keys.poll(held.__contains__,True),set())
        held.add(0x11)
        self.assertEqual(keys.poll(held.__contains__,True),{'overlay'})


class StudioOptionsTests(unittest.TestCase):
    def test_studio_update_toggle_notification_and_manual_check(self):
        from darkcarnival import updater
        from darkcarnival.preferences import UPDATES_PAGE
        from darkcarnival.studio_updates import RELEASES

        with tempfile.TemporaryDirectory() as tmp, patch.object(config,'data_dir',return_value=tmp):
            path = Path(tmp)/'studio.json'
            self.assertTrue(launcher.settings(path)['check_updates'])
            path.write_text('{"check_updates":false}',encoding='utf8')
            try:
                root = tk.Tk()
            except tk.TclError as exc:
                self.skipTest(str(exc))
            self.addCleanup(root.destroy)
            root.withdraw()
            pending = SimpleNamespace(done=False,info=None)
            newer = updater.UpdateInfo(current='2.0.0',latest='v9.0.0',available=True,url='https://example.test')
            with patch.object(launcher.main,'_updates_enabled',return_value=True), \
                    patch.object(updater,'start_check',return_value=pending) as start:
                app = launcher.Launcher(root)
                start.assert_not_called()
                app.open_updates()
                form = app.preferences
                self.assertEqual(app.navigation.current,UPDATES_PAGE)
                self.assertIn('выключена',form.update_label.cget('text'))
                toggle = form.vars['check_updates'][0]
                toggle.set(True)
                form.save()
                self.assertTrue(app.updates.checking)
                self.assertTrue(launcher.settings(path)['check_updates'])
                toggle.set(False)
                form.save()
                self.assertIsNone(app.updates.job)
                self.assertFalse(app.updates.checking)
                self.assertFalse(launcher.settings(path)['check_updates'])
                pending.info, pending.done = newer, True
                self.assertFalse(app.updates.available)
                app.updates.check()
                self.assertEqual(start.call_count,2)
                root.after_cancel(app.updates.job)
                app.updates.complete()
                self.assertTrue(app.updates.available)
                self.assertIn('v9.0.0',form.update_label.cget('text'))
                self.assertEqual(app.update_button.winfo_manager(),'place')
                with patch('darkcarnival.studio_updates.webbrowser.open') as browser:
                    app.updates.open_release()
                    browser.assert_called_once_with(f'{RELEASES}/tag/v9.0.0')
                self.assertFalse(launcher.settings(path)['check_updates'])

    def test_preferences_hide_both_legacy_choices_and_persist_explicit_grid(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config,'data_dir',return_value=tmp):
            file = Path(tmp)/'studio.json'
            file.write_text('{"version":4,"display_mode":"both","marker_mode":"all"}')
            self.assertEqual(launcher.settings(file)['display_mode'],'overlay')
            self.assertEqual(launcher.settings(file)['marker_mode'],'loot')
            try:
                root = tk.Tk()
            except tk.TclError as exc:
                self.skipTest(str(exc))
            self.addCleanup(root.destroy)
            root.withdraw()
            app = launcher.Launcher(root)
            displayed = [app.c.itemcget(i,'text') for i in app.c.find_all() if app.c.type(i)=='text']
            self.assertNotIn('Все ящики',displayed)
            self.assertNotIn('Повторы',displayed)
            from darkcarnival.settings_widgets import Slider, Switch
            app.open_preferences()
            form = app.preferences
            self.assertIs(form.panel.winfo_toplevel(),root)
            root.update_idletasks()
            self.assertEqual(form.heading.cget('text'), 'Визуал')
            form.nav[1].activate()
            root.update_idletasks()
            self.assertEqual(form.heading.cget('text'), 'Бинды')
            self.assertFalse(form.tabs[0].place_info())
            self.assertEqual(form.tabs[1].winfo_manager(), 'place')
            app.step(-1)
            self.assertEqual(app.navigation.current,0)
            app.step(1)
            self.assertEqual(app.navigation.current,1)
            app.step(-1)
            widgets = [w for card in form.tabs[0].winfo_children() for w in card.winfo_children()]
            grid_switch = next(w for w in widgets if isinstance(w, Switch) and w.var is form.grid)
            grid_switch.key(SimpleNamespace(keysym='space'))
            slider = next(w for w in widgets if isinstance(w, Slider))
            slider.key(SimpleNamespace(keysym='Home'))
            self.assertEqual(form.opacity_label.cget('text'), '45%')
            form.binds['record'].set('Ctrl+F12')
            form.save()
            self.assertEqual(launcher.settings(file)['display_mode'],'both')
            self.assertEqual(launcher.settings(file)['opacity'],45)
            self.assertEqual(json.loads(file.read_text(encoding='utf8'))['binds']['record'],'Ctrl+F12')

    def test_draft_survives_history_navigation_and_save_keeps_main_changes(self):
        from darkcarnival.navigation import History
        nav = History('home')
        nav.go(0)
        nav.go(1)
        nav.step(-1)
        nav.go(2)
        self.assertEqual(nav.pages,['home',0,2])
        self.assertFalse(nav.available(1))

        with tempfile.TemporaryDirectory() as tmp, patch.object(config,'data_dir',return_value=tmp):
            try:
                root = tk.Tk()
            except tk.TclError as exc:
                self.skipTest(str(exc))
            self.addCleanup(root.destroy)
            root.withdraw()
            app = launcher.Launcher(root)
            app.open_preferences()
            form = app.preferences
            app.go(1)
            form.listen(form.binds['record'])
            self.assertIsNotNone(form.capturing)
            self.assertIs(form.capturing[0].winfo_toplevel(),root)
            form.binds['record'].set('Ctrl+F11')
            app.go('home')
            self.assertIsNone(form.capturing)
            app.change('marker_mode','heart')
            app.step(-1)
            self.assertEqual(form.binds['record'].get(),'Ctrl+F11')
            form.save()
            self.assertEqual(app.cfg['marker_mode'],'heart')
            self.assertFalse(any(isinstance(w,tk.Toplevel) for w in root.winfo_children()))

    def test_report_counts_recovered_frames_separately_from_lost(self):
        meter = telemetry.Meter()
        meter.frame(.01,.02,3,True,True)
        meter.frame(.01,.02,0,False,False)
        r = Result(labels=['heart','big']+['other']*22,conf=[.8]*24,incomplete=True)
        result = meter.report(SimpleNamespace(grid=SimpleNamespace(w=1440,h=810)),r,'mock')
        self.assertEqual((result['skipped'],result['recovered'],result['gaps']),(3,1,1))
        self.assertIsNone(result['confidence'])


class VisionTests(unittest.TestCase):
    def test_wide_aspect_and_override(self):
        cfg = dict(config.default_config(),studio=True)
        wide = vision.default_grid(cfg,2560,1080)
        reference = vision.default_grid(cfg,1920,1080)
        np.testing.assert_allclose(wide.slots-reference.slots,np.tile([320,0],(24,1)),atol=.001)
        corners = [(.17,.15),(.77,.15),(.15,.65),(.85,.65)]
        cfg['field_profiles'] = {vision.aspect_key(2560,1080):corners}
        np.testing.assert_allclose(vision.default_grid(cfg,2560,1080).corners,
                                   np.asarray(corners)*[2560,1080])

    def test_registration_recovers_small_translated_field(self):
        w,h = 800,450
        frame = np.random.default_rng(71).integers(25,185,(h,w,3),dtype=np.uint8)
        moved = cv2.warpAffine(frame,np.float32([[1,0,8],[0,1,5]]),(w,h))
        grid = vision.default_grid(dict(config.default_config(),studio=True),w,h)
        r = Registration()
        self.assertIsNone(r.update(frame,grid,0.))
        shifted = r.update(moved,grid,.07)
        self.assertIsNotNone(shifted)
        np.testing.assert_allclose(shifted.slots-grid.slots,np.tile([8,5],(24,1)),atol=2)

    def test_holdout_contains_no_training_video(self):
        inputs = [(None,c,g,None) for c in learning.CLASSES for g in ('clip-a','clip-b','clip-c') for _ in range(6)]
        a,b = learning._separate(inputs)
        self.assertFalse({r[2] for r in a}&{r[2] for r in b})

    def test_local_training_does_not_replace_worse_model(self):
        rng = np.random.default_rng(17)
        patches,labels,groups = [],[],[]
        for group in ('a','b','c'):
            for label,bgr in zip(learning.CLASSES,([65,65,65],[12,181,244],[45,26,230])):
                for _ in range(7):
                    pixels = np.ones((32,32,3),np.int16)*bgr+rng.integers(-5,6,(32,32,3))
                    patches.append(pixels.astype(np.uint8))
                    labels.append(label)
                    groups.append(group)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder/'model.npz'
            np.savez(folder/'training.npz',patches=patches,labels=labels,groups=groups)
            with patch.object(learning,'_baseline',return_value='other'):
                report = learning.train(folder,out)
            self.assertTrue(report['accepted'])
            self.assertEqual(learning.load(out).predict(patches[10])[0],'gold')
            original = out.read_bytes()
            with patch.object(learning,'_baseline',side_effect=lambda p,k:learning.load(out).predict(p)[0]):
                report = learning.train(folder,out)
            self.assertFalse(report['accepted'])
            self.assertEqual(out.read_bytes(),original)


if __name__ == '__main__':
    unittest.main()
