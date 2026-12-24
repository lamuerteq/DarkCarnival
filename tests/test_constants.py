"""Centralized constants: exact values, re-exports and leaf-module guarantee."""
import ast
import pathlib
import unittest

import numpy as np

from darkcarnival import (
    calibration, capture, config, constants, crate_tracker, main, overlay,
    session, shuffle, trigger, ui, vision, watcher,
)

EXPECTED = {
    # trigger / panel / timer
    'PANEL_MIN': 0.70,
    'PANEL_EVERY_S': 0.25,
    'TIMER_EVERY_S': 0.0,
    'PANEL_ON': 2,
    'PANEL_GONE_S': 8.0,
    'DIGITS_MIN': 2,
    'DIGITS_RECENT_S': 3.0,
    'TITLE_ON': 2,
    'RETRY_COOLDOWN_S': 6.0,
    'TRIGGER_EPS': 1e-6,
    # watcher
    'GAME_TIMER_EVERY_S': 0.2,
    'GAME_PANEL_EVERY_S': 1.0,
    'GAME_PANEL_GONE_S': 10.0,
    'END_HOLD_S': 0.30,
    'WATCHER_END_EPS': 1e-6,
    # vision / grid / loot
    'COLS': 6,
    'ROWS': 4,
    'N_SLOTS': 24,
    'START_SIGNAL_MIN': 0.68,
    'REF_W': 1440,
    'REF_H': 810,
    'LID_S_MAX': 100,
    'LID_V_MIN': 45,
    'LID_V_MAX': 170,
    'EVIDENCE_SIDE': 12.5,
    'PATCH_W': 64,
    'PATCH_H': 60,
    'GOLD_MAX_W': 0.40,
    'GOLD_MAX_H': 0.29,
    'ANCHOR_TOL_X': 0.20,
    'ANCHOR_TOL_UP': 0.18,
    'ANCHOR_TOL_DOWN': 0.26,
    'HEART_MIN_AREA': 0.15,
    'HEART_MAX_AREA': 1.4,
    'HEART_MAX_CC': 1.3,
    'HEART_MAX_EXTENT': 2.0,
    'OCCLUDED_CONF': 0.3,
    'LOOT_BIG_MIN': 0.09,
    'LOOT_BIG_PROMOTE_MIN': 0.045,
    'LOOT_SAMPLE_EVERY_S': 1.0 / 6.0,
    'LOOT_MAX_SAMPLES': 40,
    'LOOT_MIN_SAMPLES': 3,
    'LOOT_FINALIZE_MAX_STALENESS': 3,
    # session / reveal / opening
    'REVEAL_LOOT_MIN': 14,
    'REVEAL_KEEP_MIN': 8,
    'REVEAL_ENTER_S': 0.15,
    'REVEAL_LOST_S': 1.5,
    'REVEAL_MIN_FRAMES': 8,
    'CRATES_FEW': 4,
    'CRATES_DROP': 12,
    'DROP_SETTLE_S': 0.30,
    'DROP_ABORT_S': 1.0,
    'OPEN_TAU_S': 0.35,
    'OPEN_ON': 0.85,
    'OPEN_OFF': 0.10,
    'OPEN_HOLD_S': 0.25,
    'OPEN_CLOSE_S': 0.70,
    'OPEN_BACK_OCC': 0.46,
    'OPEN_BACK_L55': 0.42,
    'OPEN_DEEP_OCC': 0.165,
    'OPEN_REL_OCC': 0.25,
    'OPEN_HERO_OCC': 0.30,
    'OPEN_FLASH_SLOTS': 1,
    'OPEN_FLASH_OCC': 0.88,
    'OPEN_BLACK_MV': 12.0,
    'GAME_OVER_S': 1.5,
    'NO_REVEAL_S': 15.0,
    'CAMERA_STILL_PX': 1.2,
    'CAMERA_STILL_S': 0.2,
    'LOOT_EVERY_S': 0.05,
    'LOW_CONF': 0.6,
    'CONF_HIGH': 0.80,
    'AUTO_PROBE_DELAY_S': 2.5,
    'AUTO_FAIL_LOOT': 4,
    'AUTO_FIELD_TIMEOUT_S': 10.0,
    'AUTO_LATE_LOCK_S': 2.5,
    'AUTO_LATE_CONF': 0.5,
    # shuffle / burst
    'SPEED_60': 0.06,
    'EMPTY_OCC': 0.35,
    'START_EMPTY': 4,
    'END_EMPTY': 2,
    'SHUFFLE_END_HOLD_S': 0.10,
    'MIN_BURST_S': 0.12,
    'MAX_BURST_S': 3.0,
    'W_ACCEPT': 0.36,
    'MIN_PAIRS': 2,
    'W_STRONG': 0.55,
    'W_LONELY': 0.28,
    'WAVE_MIN_MARGIN': 0.0,
    'WAVE_MIN_QUALITY': 0.10,
    'TAINT_CONF': 0.35,
    'WAVE_PAIRS': 10,
    # crate tracker
    'CRATE_AREA_MIN_FACTOR': 0.2,
    'CRATE_AREA_MAX_FACTOR': 4.0,
    'CRATE_LID_S_LO': 50,
    'CRATE_LID_S_MEAN_MAX': 54.0,
    'CRATE_LID_FILL_MIN': 0.25,
    'CRATE_SIM_SEED': 0x0C0FFEE,
    'CRATE_PRIMARY_COMMIT_MIN': 15,
    'CRATE_STEADY_EARLY_MIN': 10,
    'CRATE_PRIO_SIM': 3,
    'CRATE_MIN_VISIBLE': 4,
    # capture
    'PREFERRED': 'auto',
    'NO_FRAME_SWITCH_S': 2.0,
    'GA_ROOT': 2,
    'CAPTURE_FPS_MIN': 5,
    'CAPTURE_FPS_MAX': 240,
    'CAPTURE_JOIN_TIMEOUT_S': 1.5,
    # overlay / ui
    'COLOR_BG': '#140b1f',
    'COLOR_PANEL': '#1c1029',
    'COLOR_PURPLE': '#8f5cff',
    'COLOR_DIM': '#5d4a78',
    'COLOR_RED': '#ff4d6d',
    'COLOR_GOLD': '#f5c542',
    'COLOR_MUTED': '#9a86b8',
    'COLOR_GREEN': '#5fe3a1',
    'OVERLAY_KEY': '#010203',
    'OVERLAY_CONF_TRACK': '#2a1b40',
    'CONF_BAR_H': 4.0,
    'CONF_BAR_GAP': 3.0,
    'DEFAULT_SIDE': 30.0,
    'MIN_HALF': 12.0,
    'HALF_SCALE': 0.85,
    'GLOW_PAD': 5,
    'PILL_H': 24.0,
    'PILL_GAP': 3.0,
    'PILL_MIN_W': 24.0,
    'TOP_CONTENT_FONT': 12,
    'BOTTOM_CONTENT_FONT': 10,
    'TOPMOST_INTERVAL': 0.5,
    'OVERLAY_FONT': 'Segoe UI',
    # config / app
    'APP_NAME': 'DarkCarnival',
    'OLD_APP_NAME': 'DarkCarnaval',
    'CONFIG_NAME': 'config.json',
    'DISPLAY_MODES': ('window', 'overlay', 'both'),
    'DEFAULT_DISPLAY_MODE': 'both',
    'AFTER_GAME_MODES': ('wait', 'exit', 'menu'),
    'DEFAULT_AFTER_GAME': 'wait',
    # main / live
    'TRACKER_MIN_INTERVAL_S': 1.0 / 30.0,
    'VK_F8': 0x77,
    'VK_ESCAPE': 0x1B,
    'FOCUS_FULL_CHECK_S': 0.5,
    'CAPTURE_RETRY_S': 1.0,
    'LIVE_RESUME_PAUSE_S': 1.0,
    # calibration gates
    'CALIB_GRID_MIN_W_FRAC': 0.17,
    'CALIB_GRID_MIN_H_FRAC': 0.08,
    'CALIB_GRID_LO_FRAC': -0.35,
    'CALIB_GRID_HI_FRAC': 1.35,
}


class ConstantsTests(unittest.TestCase):
    def test_expected_values(self):
        for name, value in EXPECTED.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(constants, name), value)

    def test_leaf_module_imports_nothing_from_package(self):
        src = pathlib.Path(constants.__file__).read_text(encoding='utf-8')
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                self.fail(f'relative import in constants.py: {node.module}')
            if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('darkcarnival'):
                self.fail(f'package import in constants.py: {node.module}')
            if isinstance(node, ast.Import) and any(
                    a.name.startswith('darkcarnival') for a in node.names):
                self.fail('package import in constants.py')

    def test_arrays_bit_identical(self):
        self.assertTrue(np.array_equal(
            shuffle.S_LEVELS, np.linspace(0.10, 0.42, 8)))
        self.assertTrue(np.array_equal(
            shuffle.S_FINE, np.linspace(0.02, 0.50, 25)))
        self.assertEqual(shuffle.S_LEVELS.dtype, np.float64)
        self.assertEqual(shuffle.S_FINE.dtype, np.float64)
        self.assertIs(shuffle.S_LEVELS, constants.S_LEVELS)
        self.assertIs(shuffle.S_FINE, constants.S_FINE)
        self.assertTrue(np.array_equal(
            vision.REF_ROW_SIDE, np.array([24.9, 28.8, 35.9, 47.7])))
        self.assertTrue(np.array_equal(
            vision.REF_ROW_STEP, np.array([125.4, 139.4, 157.2, 179.8])))

    def test_trigger_reexports(self):
        self.assertEqual(trigger.PANEL_MIN, constants.PANEL_MIN)
        self.assertEqual(trigger.RETRY_COOLDOWN_S, 6.0)
        gt = trigger.GameTrigger
        self.assertEqual(gt.PANEL_EVERY_S, 0.25)
        self.assertEqual(gt.TIMER_EVERY_S, 0.0)
        self.assertEqual(gt.PANEL_ON, 2)
        self.assertEqual(gt.PANEL_GONE_S, 8.0)
        self.assertEqual(gt.DIGITS_MIN, 2)
        self.assertEqual(gt.DIGITS_RECENT_S, 3.0)
        self.assertEqual(gt.TITLE_ON, 2)
        self.assertEqual(gt._EPS, 1e-6)
        self.assertEqual(trigger._TITLE_BAND_H, 128)
        self.assertEqual(trigger._EARLY_EXIT, 0.85)
        self.assertEqual(trigger._PANEL_SCALES,
                         (0.90, 0.925, 0.95, 0.975, 1.0, 1.025, 1.05, 1.075, 1.10))
        self.assertEqual(trigger._TIMER_INV_SCALES, (0.975, 0.95, 0.925, 0.90))

    def test_watcher_reexports(self):
        self.assertEqual(watcher.END_HOLD_S, 0.30)
        self.assertEqual(watcher.RETRY_COOLDOWN_S, 6.0)
        self.assertEqual(watcher.GAME_TIMER_EVERY_S, 0.2)
        self.assertEqual(watcher.GAME_PANEL_EVERY_S, 1.0)
        self.assertEqual(watcher.GAME_PANEL_GONE_S, 10.0)
        self.assertEqual(watcher._END_EPS, 1e-6)

    def test_shuffle_reexports(self):
        self.assertEqual(shuffle.END_HOLD_S, 0.10)
        self.assertEqual(shuffle.START_EMPTY, 4)
        self.assertEqual(shuffle.END_EMPTY, 2)
        self.assertEqual(shuffle.MAX_BURST_S, 3.0)
        self.assertEqual(shuffle.W_ACCEPT, 0.36)
        self.assertEqual(shuffle.W_STRONG, 0.55)
        self.assertEqual(shuffle.W_LONELY, 0.28)
        self.assertEqual(shuffle.EMPTY_OCC, 0.35)

    def test_session_reexports(self):
        self.assertEqual(session.REVEAL_LOOT_MIN, 14)
        self.assertEqual(session.REVEAL_KEEP_MIN, 8)
        self.assertEqual(session.NO_REVEAL_S, 15.0)
        self.assertEqual(session.LOW_CONF, 0.6)
        self.assertEqual(session.OPEN_ON, 0.85)
        self.assertEqual(session.OPEN_TAU_S, 0.35)
        self.assertEqual(session.OPEN_OFF, 0.10)
        self.assertEqual(session.DROP_SETTLE_S, 0.30)
        self.assertEqual(session.DROP_ABORT_S, 1.0)
        self.assertEqual(session.CRATES_FEW, 4)
        self.assertEqual(session.CRATES_DROP, 12)
        self.assertEqual(session.AUTO_PROBE_DELAY_S, 2.5)
        self.assertEqual(session.AUTO_LATE_CONF, 0.5)
        self.assertEqual(session.EMPTY_OCC, 0.35)
        self.assertEqual(session.START_EMPTY, 4)

    def test_vision_reexports(self):
        self.assertEqual(vision.COLS, 6)
        self.assertEqual(vision.ROWS, 4)
        self.assertEqual(vision.N_SLOTS, 24)
        self.assertEqual(vision.START_SIGNAL_MIN, 0.68)
        self.assertEqual(vision.LID_S_MAX, 100)
        self.assertEqual(vision.LID_V_MIN, 45)
        self.assertEqual(vision.LID_V_MAX, 170)
        self.assertEqual(vision.EVIDENCE_SIDE, 12.5)
        self.assertEqual((vision.PATCH_W, vision.PATCH_H), (64, 60))
        self.assertEqual(vision.PATCH_SIDE, 64 / 2.6)
        self.assertEqual(vision._PATCH_SIDE_PX, 64 / 2.6)
        self.assertEqual(vision._PATCH_AREA_S2, (64 / 2.6) ** 2)
        self.assertEqual(vision.ANCHOR_TOL, 0.20)
        self.assertEqual(vision.OCCLUDED_CONF, 0.3)
        self.assertEqual(vision.HEART_MIN_AREA, 0.15)
        acc = vision.LootAccumulator
        self.assertEqual(acc.BIG_MIN, 0.09)
        self.assertEqual(acc.BIG_PROMOTE_MIN, 0.045)
        self.assertEqual(acc.HEART_MIN, 0.15)
        self.assertEqual(acc.SAMPLE_EVERY_S, 1.0 / 6.0)
        self.assertEqual(acc.MAX_SAMPLES, 40)
        self.assertEqual(acc.MIN_SAMPLES, 3)
        self.assertEqual(acc.FINALIZE_MAX_STALENESS, 3)
        self.assertEqual(vision._GOLD_LO, (10, 90, 105))
        self.assertEqual(vision._RED_LO1, (0, 140, 110))
        self.assertEqual(vision._RED_LO2, (172, 140, 110))
        self.assertEqual(vision._BLUE_HI, (130, 255, 255))

    def test_capture_reexports(self):
        self.assertEqual(capture.PREFERRED, 'auto')
        self.assertEqual(capture.NO_FRAME_SWITCH_S, 2.0)
        self.assertEqual(capture.GA_ROOT, 2)

    def test_overlay_ui_reexports(self):
        self.assertEqual(overlay.KEY, '#010203')
        self.assertEqual(overlay.CRATE_COLOR, '#8f5cff')
        self.assertEqual(overlay.OPENED_COLOR, '#5d4a78')
        self.assertEqual(overlay.HEART_COLOR, '#ff4d6d')
        self.assertEqual(overlay.BIG_COLOR, '#f5c542')
        self.assertEqual(overlay.MUTED, '#9a86b8')
        self.assertEqual(overlay.BADGE_DARK, '#140b1f')
        self.assertEqual(overlay.PILL_BG, '#1c1029')
        self.assertEqual(overlay.CONF_TRACK, '#2a1b40')
        self.assertEqual(overlay.LOW_CONF, 0.6)
        self.assertEqual(overlay.CONF_HIGH, 0.80)
        self.assertEqual(overlay.FONT, 'Segoe UI')
        self.assertEqual(ui.BG, '#140b1f')
        self.assertEqual(ui._PANEL, '#1c1029')
        self.assertEqual(ui.MUTED, '#9a86b8')
        self.assertEqual(ui.GOLD, '#f5c542')
        self.assertEqual(ui.RED, '#ff4d6d')
        self.assertEqual(ui.GREEN, '#5fe3a1')
        self.assertEqual(ui.PURPLE, '#8f5cff')
        self.assertEqual(ui.LOW_CONF, 0.6)
        self.assertEqual(ui.CONF_HIGH, 0.80)
        self.assertEqual(ui.ROWS, 4)
        # треки уверенности в overlay и ui различаются и сохранены как были
        self.assertEqual(ui._CONF_TRACK, '#4a3862')

    def test_config_reexports(self):
        self.assertEqual(config.APP_NAME, 'DarkCarnival')
        self.assertEqual(config.OLD_APP_NAME, 'DarkCarnaval')
        self.assertEqual(config.CONFIG_NAME, 'config.json')
        self.assertEqual(config.DISPLAY_MODES, ('window', 'overlay', 'both'))
        self.assertEqual(config.DEFAULT_DISPLAY_MODE, 'both')
        self.assertEqual(config.AFTER_GAME_MODES, ('wait', 'exit', 'menu'))
        self.assertEqual(config.DEFAULT_AFTER_GAME, 'wait')
        self.assertEqual(config.DISPLAY_MODE_LABELS, {
            'window': 'окно поверх игры',
            'overlay': 'поверх Dota (ESP)',
            'both': 'оба (окно + ESP)',
        })

    def test_main_reexports(self):
        self.assertEqual(main.TRACKER_MIN_INTERVAL_S, 1.0 / 30.0)
        self.assertEqual(main.VK_F8, 0x77)
        self.assertEqual(main.FOCUS_FULL_CHECK_S, 0.5)
        self.assertEqual(main.CAPTURE_RETRY_S, 1.0)
        self.assertEqual(main.LIVE_RESUME_PAUSE_S, 1.0)
        self.assertEqual(main.TRACKED_PHASES,
                         frozenset({'drop', 'shuffle', 'settled', 'opening'}))

    def test_crate_tracker_reexports(self):
        self.assertEqual(crate_tracker._AREA_MIN_FACTOR, 0.2)
        self.assertEqual(crate_tracker._AREA_MAX_FACTOR, 4.0)
        self.assertEqual(crate_tracker._LID_S_LO, 50)
        self.assertEqual(crate_tracker._LID_S_MEAN_MAX, 54.0)
        self.assertEqual(crate_tracker._LID_S_LO_FRAC_MIN, 0.28)
        self.assertEqual(crate_tracker._LID_PINK_FRAC_MIN, 0.55)
        self.assertEqual(crate_tracker._LID_FILL_MIN, 0.25)
        self.assertEqual(crate_tracker._SIDE_RATIO_MIN, 0.6)
        self.assertEqual(crate_tracker._SIDE_RATIO_MAX, 1.8)
        self.assertEqual(crate_tracker._SIM_SEED, 0x0C0FFEE)
        self.assertEqual(crate_tracker._PRIO_STATIC, 0)
        self.assertEqual(crate_tracker._PRIO_PRIMARY, 1)
        self.assertEqual(crate_tracker._PRIO_VOTING, 2)
        self.assertEqual(crate_tracker._PRIO_SIM, 3)
        self.assertEqual(crate_tracker._LID_LO, (0, 0, 46))
        self.assertEqual(crate_tracker._LID_HI, (179, 99, 169))
        self.assertEqual(crate_tracker.CrateTracker.MIN_VISIBLE, 4)
        self.assertEqual(crate_tracker.LID_S_MAX, 100)

    def test_calibration_reexports(self):
        self.assertEqual(calibration._GOLD_LO, (10, 90, 105))
        self.assertEqual(calibration._GOLD_HI, (34, 255, 255))
        self.assertEqual(calibration._RED_LO1, (0, 140, 110))
        self.assertEqual(calibration._RED_LO2, (172, 140, 110))
        self.assertEqual(calibration._BLUE_LO, (90, 90, 80))
        self.assertEqual(calibration._BLUE_HI, (130, 255, 255))


if __name__ == '__main__':
    unittest.main()
