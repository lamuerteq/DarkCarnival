"""Снимок публичного API DarkCarnival: импорт, имена, методы, сигнатуры, константы.

Тест защищает от случайного переименования/удаления публичных функций,
классов, методов и ключевых констант (в т.ч. после централизации constants.py
и аддитивных слоёв config_schema / logging_setup / safe_ops). Новые имена
добавлять можно — проверяется, что все ожидаемые имена на месте и имеют
прежний тип/сигнатуру.
"""
import dataclasses
import importlib
import inspect
import logging
import tempfile
import unittest
from unittest import mock

from darkcarnival import config

REQUIRED = object()
ANY_STR = object()

# module -> (public functions, public classes), только определённые в модуле.
PUBLIC_NAMES = {
    'capture': (['backend_name', 'screen_size', 'window_present', 'window_active',
                 'find_game_window', 'game_presence', 'grab_once'], ['ScreenCapture']),
    'vision': (['start_signal_score', 'start_signal', 'grid_homography', 'loot_metrics',
                'loot_visible', 'loot_patches', 'bag_anchor', 'patch_metrics',
                'lid_mask', 'snap_to_lid'], ['Grid', 'Evidence', 'LootAccumulator']),
    'overlay': (['conf_color', 'conf_text', 'conf_key', 'marker_specs', 'draw_markers'],
                ['OverlayWindow']),
    'config': (['default_config', 'data_dir', 'old_data_dir', 'config_path', 'load', 'save'], []),
    'trigger': (['panel_score', 'panel_visible', 'timer_features', 'timer_state'],
                ['GameTrigger']),
    'watcher': ([], ['Watcher']),
    'session': (['make_picks'], ['Result', 'Session']),
    'shuffle': (['best_matching'], ['BurstDecoder']),
    'crate_tracker': ([], ['TrackerState', 'CrateTracker']),
    'calibration': (['apply_h', 'grid_corners_uv', 'grid_from_corners', 'grid_from_lattice_h',
                     'grid_from_tracker_homography', 'grids_max_corner_diff',
                     'detect_boards', 'detect_lids', 'loot_spots', 'fit_lattice_struct',
                     'build_reveal_grid'], ['RevealCalibrator', 'FieldCalibrator']),
    'main': (['run_live', 'banner', 'menu', 'main'], ['LiveRunner']),
    'ui': (['enable_dpi_awareness', 'view', 'conf_color', 'conf_text', 'overall_conf',
            'status_text', 'draw_heart', 'draw_bag', 'draw_crate'], ['GridWindow']),
    'updater': (['parse_version', 'is_newer', 'check_latest', 'format_update_notice',
                 'start_check'], ['UpdateInfo', 'UpdateCheckHandle']),
    'logging_setup': (['log_dir', 'log_path', 'resolve_level', 'setup_logging',
                       'get_logger'], []),
    'config_schema': (['as_defaults', 'from_dict', 'to_dict', 'validate_config',
                       'load_typed'], ['AppConfig']),
    'safe_ops': (['safe_call', 'safe_find_game_window', 'safe_game_presence',
                  'safe_window_active', 'safe_load_config', 'safe_save_config'], []),
}

# Публичные методы/свойства ключевых классов (снимок имён).
CLASS_MEMBERS = {
    'capture.ScreenCapture': ('alive', 'start', 'latest_with_seq', 'stop'),
    'vision.Grid': ('to_small', 'side_at_y', 'from_config'),
    'vision.Evidence': ('box_mean', 'box_mean_at', 'occupancy'),
    'vision.LootAccumulator': ('frames', 'sample_due', 'feed_frame', 'finalize', 'classify'),
    'overlay.OverlayWindow': ('place_region', 'show', 'hide', 'destroy', 'render'),
    'trigger.GameTrigger': ('reset', 'retry_cooldown_left', 'due', 'update'),
    'watcher.Watcher': ('wants_fps', 'update', 'paused', 'mouse_locked', 'result'),
    'session.Session': ('start_game', 'note_timer', 'pause', 'toggle_pause', 'update',
                        'bursts_expected', 'slot_conf', 'result'),
    'shuffle.BurstDecoder': ('set_grid', 'reset', 'update', 'quality'),
    'crate_tracker.CrateTracker': ('reset', 'state', 'update'),
    'calibration.RevealCalibrator': ('reset', 'observe'),
    'calibration.FieldCalibrator': ('reset', 'observe'),
    'main.LiveRunner': ('session', 'stage', 'start', 'set_active', 'paused',
                        'toggle_pause', 'live_done', 'maintenance', 'stop'),
    'ui.GridWindow': ('size', 'place', 'show', 'hide', 'destroy', 'render'),
    'updater.UpdateCheckHandle': ('info', 'done', 'wait', 'notice', 'join'),
}

DATACLASS_FIELDS = {
    'session.Result': ('t', 'phase', 'labels', 'reveal', 'preview', 'opened', 'picks',
                       'bursts', 'in_burst', 'quality', 'reveal_conf', 'crates', 'loot_seen',
                       'has_answer', 'note', 'paused', 'mouse_locked', 'finished',
                       'stage', 'conf', 'bursts_expected'),
    'crate_tracker.TrackerState': ('points', 'sides', 'count', 'homography'),
    'updater.UpdateInfo': ('current', 'latest', 'url', 'available', 'error'),
    'config_schema.AppConfig': (
        'version', 'window_title', 'fps', 'capture', 'client_w', 'client_h', 'corners',
        'lock_mouse', 'max_mouse_lock_s', 'bursts_per_game', 'after_game',
        'close_after_unlock_s', 'background', 'display_mode', 'loot_counts',
        'grid_x', 'grid_y', 'check_updates'),
}

# (module, qualname, ((param, default[, kind]), ...)); default REQ = обязательный.
SIGNATURES = [
    # ---- capture
    ('capture', 'backend_name', ()),
    ('capture', 'screen_size', ()),
    ('capture', 'window_present', (('hwnd', REQUIRED),)),
    ('capture', 'window_active', (('hwnd', REQUIRED),)),
    ('capture', 'find_game_window', (('title_part', 'Dota 2'),)),
    ('capture', 'game_presence', (('title_part', 'Dota 2'),)),
    ('capture', 'grab_once', (('region', REQUIRED),)),
    ('capture', 'ScreenCapture', (('region', REQUIRED), ('fps', 60))),
    ('capture', 'ScreenCapture.start', (('self', REQUIRED),)),
    ('capture', 'ScreenCapture.stop', (('self', REQUIRED),)),
    ('capture', 'ScreenCapture.latest_with_seq', (('self', REQUIRED),)),
    ('capture', 'ScreenCapture.alive', (('self', REQUIRED),)),
    # ---- vision
    ('vision', 'Grid', (('corners', REQUIRED), ('frame_w', REQUIRED), ('frame_h', REQUIRED))),
    ('vision', 'Grid.from_config', (('cfg', REQUIRED), ('frame_w', REQUIRED), ('frame_h', REQUIRED))),
    ('vision', 'Grid.to_small', (('self', REQUIRED), ('pts', REQUIRED))),
    ('vision', 'Grid.side_at_y', (('self', REQUIRED), ('y', REQUIRED))),
    ('vision', 'Evidence', (('frame', REQUIRED), ('grid', REQUIRED))),
    ('vision', 'Evidence.box_mean', (('self', REQUIRED), ('pts_small', REQUIRED), ('half', REQUIRED))),
    ('vision', 'Evidence.box_mean_at', (('self', REQUIRED), ('idx', REQUIRED))),
    ('vision', 'Evidence.occupancy', (('self', REQUIRED),)),
    ('vision', 'LootAccumulator', (('n_big', 12), ('n_heart', 1))),
    ('vision', 'LootAccumulator.sample_due', (('self', REQUIRED), ('t', REQUIRED))),
    ('vision', 'LootAccumulator.feed_frame', (('self', REQUIRED), ('frame', REQUIRED),
                                              ('grid', REQUIRED), ('t', REQUIRED))),
    ('vision', 'LootAccumulator.finalize', (('self', REQUIRED),)),
    ('vision', 'LootAccumulator.classify', (('self', REQUIRED), ('full', False))),
    ('vision', 'loot_metrics', (('evid', REQUIRED),)),
    ('vision', 'loot_visible', (('gold', REQUIRED), ('red', REQUIRED), ('blue', REQUIRED))),
    ('vision', 'start_signal', (('frame', REQUIRED),)),
    ('vision', 'start_signal_score', (('frame', REQUIRED),)),
    ('vision', 'loot_patches', (('frame', REQUIRED), ('grid', REQUIRED))),
    ('vision', 'bag_anchor', (('k', REQUIRED),)),
    ('vision', 'patch_metrics', (('patch', REQUIRED), ('anchor', None))),
    ('vision', 'lid_mask', (('frame', REQUIRED),)),
    ('vision', 'snap_to_lid', (('frame', REQUIRED), ('x', REQUIRED), ('y', REQUIRED),
                               ('expected_side', REQUIRED))),
    ('vision', 'grid_homography', (('corners', REQUIRED),)),
    # ---- overlay
    ('overlay', 'OverlayWindow', (('master', REQUIRED), ('title', ANY_STR))),
    ('overlay', 'OverlayWindow.render', (('self', REQUIRED), ('res', REQUIRED),
                                         ('tracker_state', REQUIRED), ('paused', False),
                                         ('extra', ''))),
    ('overlay', 'OverlayWindow.place_region', (('self', REQUIRED), ('region', REQUIRED))),
    ('overlay', 'OverlayWindow.show', (('self', REQUIRED),)),
    ('overlay', 'OverlayWindow.hide', (('self', REQUIRED),)),
    ('overlay', 'OverlayWindow.destroy', (('self', REQUIRED),)),
    ('overlay', 'marker_specs', (('res', REQUIRED), ('tracker_state', REQUIRED))),
    ('overlay', 'draw_markers', (('cv', REQUIRED), ('specs', REQUIRED))),
    ('overlay', 'conf_color', (('conf', REQUIRED),)),
    ('overlay', 'conf_text', (('conf', REQUIRED),)),
    ('overlay', 'conf_key', (('conf', REQUIRED),)),
    # ---- config
    ('config', 'default_config', ()),
    ('config', 'data_dir', ()),
    ('config', 'old_data_dir', ()),
    ('config', 'config_path', (('base_dir', None),)),
    ('config', 'load', (('base_dir', None),)),
    ('config', 'save', (('base_dir', REQUIRED), ('cfg', REQUIRED))),
    # ---- trigger
    ('trigger', 'GameTrigger', ()),
    ('trigger', 'GameTrigger.update', (('self', REQUIRED), ('frame', REQUIRED), ('t', REQUIRED))),
    ('trigger', 'GameTrigger.reset', (('self', REQUIRED), ('retry_cooldown', 0.0),
                                      ('now', None), ('need_fresh', False))),
    ('trigger', 'GameTrigger.due', (('self', REQUIRED), ('t', REQUIRED))),
    ('trigger', 'panel_score', (('frame', REQUIRED),)),
    ('trigger', 'panel_visible', (('frame', REQUIRED),)),
    ('trigger', 'timer_features', (('frame', REQUIRED),)),
    ('trigger', 'timer_state', (('frame', REQUIRED),)),
    # ---- watcher
    ('watcher', 'Watcher', (('grid', REQUIRED), ('cfg', None), ('simulate', True),
                            ('background', True))),
    ('watcher', 'Watcher.update', (('self', REQUIRED), ('frame', REQUIRED), ('t', REQUIRED))),
    ('watcher', 'Watcher.wants_fps', (('self', REQUIRED), ('game_fps', 60))),
    ('watcher', 'Watcher.result', (('self', REQUIRED),)),
    # ---- session
    ('session', 'Session', (('grid', REQUIRED), ('cfg', None), ('simulate', True),
                            ('log', None))),
    ('session', 'Session.start_game', (('self', REQUIRED), ('why', REQUIRED))),
    ('session', 'Session.note_timer', (('self', REQUIRED), ('state', REQUIRED))),
    ('session', 'Session.pause', (('self', REQUIRED), ('reason', 'F8'), ('recover', False))),
    ('session', 'Session.toggle_pause', (('self', REQUIRED),)),
    ('session', 'Session.update', (('self', REQUIRED), ('frame', REQUIRED), ('t', REQUIRED),
                                   ('tracker_state', None))),
    ('session', 'Session.bursts_expected', (('self', REQUIRED),)),
    ('session', 'Session.slot_conf', (('self', REQUIRED),)),
    ('session', 'Session.result', (('self', REQUIRED),)),
    ('session', 'make_picks', (('labels', REQUIRED), ('opened', ()), ('n', 3), ('conf', None))),
    # ---- shuffle
    ('shuffle', 'BurstDecoder', (('grid', REQUIRED),)),
    ('shuffle', 'BurstDecoder.set_grid', (('self', REQUIRED), ('grid', REQUIRED))),
    ('shuffle', 'BurstDecoder.reset', (('self', REQUIRED), ('classes', None))),
    ('shuffle', 'BurstDecoder.update', (('self', REQUIRED), ('evid', REQUIRED), ('t', REQUIRED),
                                        ('occ', None))),
    ('shuffle', 'BurstDecoder.quality', (('self', REQUIRED),)),
    ('shuffle', 'best_matching', (('W', REQUIRED), ('allowed', REQUIRED))),
    # ---- crate_tracker
    ('crate_tracker', 'CrateTracker', (('grid', REQUIRED), ('min_visible', 4))),
    ('crate_tracker', 'CrateTracker.reset', (('self', REQUIRED),)),
    ('crate_tracker', 'CrateTracker.update', (('self', REQUIRED), ('frame', REQUIRED))),
    # ---- calibration
    ('calibration', 'apply_h', (('H', REQUIRED), ('pts', REQUIRED))),
    ('calibration', 'grid_corners_uv', (('grid', REQUIRED),)),
    ('calibration', 'grid_from_corners', (('corners', REQUIRED), ('frame_w', REQUIRED),
                                          ('frame_h', REQUIRED))),
    ('calibration', 'grid_from_lattice_h', (('H', REQUIRED), ('frame_w', REQUIRED),
                                            ('frame_h', REQUIRED))),
    ('calibration', 'grid_from_tracker_homography', (('H', REQUIRED), ('frame_w', REQUIRED),
                                                     ('frame_h', REQUIRED),
                                                     ('base_corners', None))),
    ('calibration', 'grids_max_corner_diff', (('g1', REQUIRED), ('g2', REQUIRED))),
    ('calibration', 'detect_boards', (('frame', REQUIRED),)),
    ('calibration', 'detect_lids', (('frame', REQUIRED),)),
    ('calibration', 'loot_spots', (('frame', REQUIRED),)),
    ('calibration', 'fit_lattice_struct', (('pts', REQUIRED), ('tol', 13.0), ('row_tol', 10.0),
                                           ('frame_w', 1440), ('frame_h', 810))),
    ('calibration', 'build_reveal_grid', (('pile_frames', REQUIRED), ('frame_ref', None),
                                          ('frame_w', 1440), ('frame_h', 810),
                                          ('board_fit', None))),
    ('calibration', 'RevealCalibrator', (
        ('frame_w', REQUIRED), ('frame_h', REQUIRED), ('interval', 0.25), ('min_inl', 20),
        ('max_rms', 5.0), ('max_resid', 12.0), ('drift_px', 4.0), ('stable_span', 0.24),
        ('min_piles', 16), ('history', 6), ('tol', 13.0))),
    ('calibration', 'RevealCalibrator.observe', (('self', REQUIRED), ('frame', REQUIRED),
                                                 ('t', REQUIRED))),
    ('calibration', 'RevealCalibrator.reset', (('self', REQUIRED),)),
    ('calibration', 'FieldCalibrator', (
        ('frame_w', REQUIRED), ('frame_h', REQUIRED), ('interval', 0.25), ('min_inl', 20),
        ('max_rms', 5.0), ('max_resid', 12.0), ('scatter_px', 2.5), ('min_fits', 3),
        ('stable_span', 0.45), ('min_after_drop', 1.2), ('agree_px', 6.0),
        ('min_tracker_count', 20), ('tracker_base_corners', None), ('tol', 13.0),
        ('lid_min_side', 15.0))),
    ('calibration', 'FieldCalibrator.observe', (('self', REQUIRED), ('frame', REQUIRED),
                                                ('t', REQUIRED), ('tracker_state', None))),
    ('calibration', 'FieldCalibrator.reset', (('self', REQUIRED), ('t_drop', None))),
    # ---- main
    ('main', 'run_live', (('cfg', REQUIRED), ('background', True))),
    ('main', 'banner', (('cfg', REQUIRED),)),
    ('main', 'menu', ()),
    ('main', 'main', (('argv', None),)),
    ('main', 'LiveRunner', (('region', REQUIRED), ('cfg', REQUIRED), ('background', True),
                            ('track_crates', False))),
    ('main', 'LiveRunner.start', (('self', REQUIRED),)),
    ('main', 'LiveRunner.set_active', (('self', REQUIRED), ('active', REQUIRED))),
    ('main', 'LiveRunner.toggle_pause', (('self', REQUIRED),)),
    ('main', 'LiveRunner.live_done', (('self', REQUIRED),)),
    ('main', 'LiveRunner.maintenance', (('self', REQUIRED),)),
    ('main', 'LiveRunner.stop', (('self', REQUIRED),)),
    # ---- ui
    ('ui', 'enable_dpi_awareness', ()),
    ('ui', 'view', (('res', REQUIRED),)),
    ('ui', 'conf_color', (('conf', REQUIRED),)),
    ('ui', 'conf_text', (('conf', REQUIRED),)),
    ('ui', 'overall_conf', (('res', REQUIRED), ('labels', None), ('opened', None),
                            ('mode', None))),
    ('ui', 'status_text', (('res', REQUIRED), ('paused', False), ('fps', None))),
    ('ui', 'draw_heart', (('c', REQUIRED), ('cx', REQUIRED), ('cy', REQUIRED),
                          ('size', REQUIRED), ('fill', '#ff4d6d'), ('outline', '#b3123a'),
                          ('shine', True))),
    ('ui', 'draw_bag', (('c', REQUIRED), ('cx', REQUIRED), ('cy', REQUIRED),
                        ('size', REQUIRED), ('fill', '#e9b949'), ('dark', '#8a5a12'),
                        ('tie', '#6b3f0c'), ('text', '500'), ('font', None),
                        ('shine', True))),
    ('ui', 'draw_crate', (('c', REQUIRED), ('cx', REQUIRED), ('cy', REQUIRED),
                          ('size', REQUIRED), ('col', REQUIRED))),
    ('ui', 'GridWindow', (('master', REQUIRED), ('title', ANY_STR), ('on_close', None),
                          ('on_move', None))),
    ('ui', 'GridWindow.render', (('self', REQUIRED), ('res', REQUIRED), ('paused', False),
                                 ('extra', ''))),
    ('ui', 'GridWindow.size', (('self', REQUIRED),)),
    ('ui', 'GridWindow.place', (('self', REQUIRED), ('x', REQUIRED), ('y', REQUIRED))),
    ('ui', 'GridWindow.show', (('self', REQUIRED),)),
    ('ui', 'GridWindow.hide', (('self', REQUIRED),)),
    ('ui', 'GridWindow.destroy', (('self', REQUIRED),)),
    # ---- updater
    ('updater', 'parse_version', (('text', REQUIRED),)),
    ('updater', 'is_newer', (('latest', REQUIRED), ('current', REQUIRED))),
    ('updater', 'check_latest', (('current', None), ('timeout', 1.5),
                                 ('repo', 'lamuerteq/DarkCarnival'))),
    ('updater', 'format_update_notice', (('info', REQUIRED),)),
    ('updater', 'start_check', (('current', None), ('timeout', 1.5),
                                ('repo', 'lamuerteq/DarkCarnival'))),
    ('updater', 'UpdateInfo', (('current', REQUIRED), ('latest', None), ('url', None),
                               ('available', False), ('error', None))),
    ('updater', 'UpdateCheckHandle.wait', (('self', REQUIRED), ('timeout', None))),
    ('updater', 'UpdateCheckHandle.notice', (('self', REQUIRED),)),
    ('updater', 'UpdateCheckHandle.join', (('self', REQUIRED), ('timeout', None))),
    # ---- logging_setup
    ('logging_setup', 'setup_logging', (('level', None), ('force', False))),
    ('logging_setup', 'get_logger', (('name', 'darkcarnival'),)),
    ('logging_setup', 'log_dir', ()),
    ('logging_setup', 'log_path', ()),
    ('logging_setup', 'resolve_level', (('level', None),)),
    # ---- config_schema
    ('config_schema', 'as_defaults', ()),
    ('config_schema', 'from_dict', (('data', REQUIRED),)),
    ('config_schema', 'to_dict', (('cfg', REQUIRED),)),
    ('config_schema', 'validate_config', (('cfg', REQUIRED),)),
    ('config_schema', 'load_typed', (('base_dir', None),)),
    # ---- safe_ops
    ('safe_ops', 'safe_call', (
        ('fn', REQUIRED, inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ('args', REQUIRED, inspect.Parameter.VAR_POSITIONAL),
        ('default', None, inspect.Parameter.KEYWORD_ONLY),
        ('log', None, inspect.Parameter.KEYWORD_ONLY),
        ('kwargs', REQUIRED, inspect.Parameter.VAR_KEYWORD))),
    ('safe_ops', 'safe_find_game_window', (('title_part', 'Dota 2'),)),
    ('safe_ops', 'safe_game_presence', (('title_part', 'Dota 2'),)),
    ('safe_ops', 'safe_window_active', (('hwnd', REQUIRED),)),
    ('safe_ops', 'safe_load_config', (('base_dir', None),)),
    ('safe_ops', 'safe_save_config', (('base_dir', REQUIRED), ('cfg', REQUIRED))),
]

# Ключевые значения констант (централизация Agent 3 не должна их менять).
KEY_CONSTANTS = {
    'APP_NAME': 'DarkCarnival',
    'OLD_APP_NAME': 'DarkCarnaval',
    'CONFIG_NAME': 'config.json',
    'COLS': 6,
    'ROWS': 4,
    'N_SLOTS': 24,
    'REF_W': 1440,
    'REF_H': 810,
    'REF_CORNERS': [(408.0, 101.0), (1035.0, 103.0), (271.0, 440.0), (1170.0, 438.0)],
    'DISPLAY_MODES': ('window', 'overlay', 'both'),
    'AFTER_GAME_MODES': ('wait', 'exit', 'menu'),
    'DEFAULT_DISPLAY_MODE': 'both',
    'DEFAULT_AFTER_GAME': 'wait',
    'START_SIGNAL_MIN': 0.68,
    'PANEL_MIN': 0.7,
    'END_HOLD_S': 0.3,
    'TITLE_ON': 2,
    'RETRY_COOLDOWN_S': 6.0,
    'LOOT_VISIBLE_GOLD': 0.03,
    'LOOT_VISIBLE_RED': 0.1,
    'LOOT_VISIBLE_BLUE': 0.05,
    'VK_F8': 119,
    'VK_ESCAPE': 27,
    'OVERLAY_KEY': '#010203',
    'CAPTURE_FPS_MAX': 240,
    'MIN_FPS': 5.0,
    'START_ROI_X0': 600,
    'START_ROI_Y0': 130,
    'START_ROI_X1': 845,
    'START_ROI_Y1': 195,
    'PANEL_ROI_X0': 0,
    'PANEL_ROI_Y0': 40,
    'PANEL_ROI_X1': 280,
    'PANEL_ROI_Y1': 260,
}

# Полный снимок имён публичных констант constants.py (397 имён).
CONSTANT_NAMES = frozenset((
    'AFTER_GAME_MODES', 'AGREE_LOW', 'ALL_OPEN_HOLD_S', 'ALL_OPEN_MIN', 'ANCHOR_TOL_DOWN',
    'ANCHOR_TOL_UP', 'ANCHOR_TOL_X', 'APP_NAME', 'AUTO_DROP_LIDS_S', 'AUTO_DROP_LOOT_LOW',
    'AUTO_DROP_LOW_S', 'AUTO_FAIL_LOOT', 'AUTO_FAIL_S', 'AUTO_FIELD_TIMEOUT_S',
    'AUTO_GRID_CHANGE_PX', 'AUTO_LATE_CONF', 'AUTO_LATE_LOCK_S', 'AUTO_LID_EVERY_S',
    'AUTO_LID_MIN_SIDE', 'AUTO_MAX_REVEAL_LOCKS', 'AUTO_PROBE_DELAY_S', 'AUTO_REFINE_WINDOW_S',
    'AUTO_REVEAL_MIN_SAMPLES', 'BADGE_INK', 'BADGE_WHITE', 'BAG_ANCHOR_DX', 'BAG_ANCHOR_DY',
    'BAG_ANCHOR_X0', 'BAG_ANCHOR_Y0', 'BIG_THRESHOLD_FALLBACK', 'BIG_THRESHOLD_FLOOR',
    'BIG_THRESHOLD_GAP', 'BIG_THRESHOLD_MIN_GAP', 'BIG_THRESHOLD_NONE', 'BLUE_HI', 'BLUE_LO',
    'BORDERLINE_CONF', 'BOTTOM_CONTENT_FONT', 'BURST_LID_HALF_FACTOR', 'CALIB_GRID_HI_FRAC',
    'CALIB_GRID_LO_FRAC', 'CALIB_GRID_MIN_H_FRAC', 'CALIB_GRID_MIN_W_FRAC', 'CAMERA_MOTION_MIN_H',
    'CAMERA_MOTION_W', 'CAMERA_STILL_PX', 'CAMERA_STILL_RESP', 'CAMERA_STILL_S', 'CAPTURE_FPS_MAX',
    'CAPTURE_FPS_MIN', 'CAPTURE_JOIN_TIMEOUT_S', 'CAPTURE_RETRY_S', 'CLEAN_DEFAULT',
    'CLEAN_DIFF_MIN', 'CLEAN_MEDIAN_FACTOR', 'CLEAN_MIN_SAMPLES', 'COLOR_BG', 'COLOR_DIM',
    'COLOR_GOLD', 'COLOR_GREEN', 'COLOR_MUTED', 'COLOR_PANEL', 'COLOR_PURPLE', 'COLOR_RED', 'COLS',
    'CONFIG_NAME', 'CONF_BAR_GAP', 'CONF_BAR_H', 'CONF_HIGH', 'CRATES_DROP', 'CRATES_FEW',
    'CRATE_AREA_MAX_FACTOR', 'CRATE_AREA_MIN_FACTOR', 'CRATE_ASPECT_MAX', 'CRATE_ASPECT_MIN',
    'CRATE_EARLY_MAX_STEP', 'CRATE_LID_FILL_MIN', 'CRATE_LID_PINK_FRAC_MIN', 'CRATE_LID_S_LO',
    'CRATE_LID_S_LO_FRAC_MIN', 'CRATE_LID_S_MEAN_MAX', 'CRATE_LOW_SIDE_MAX', 'CRATE_LOW_SIDE_MIN',
    'CRATE_LOW_SUPPORT_POINTS', 'CRATE_LOW_SUPPORT_SPREAD', 'CRATE_MATCH_MIN_PX',
    'CRATE_MATCH_SIDE_FACTOR', 'CRATE_MAX_BBOX_FACTOR', 'CRATE_MIN_BLOB_AREA', 'CRATE_MIN_VISIBLE',
    'CRATE_PRIMARY_COMMIT_MIN', 'CRATE_PRIO_PRIMARY', 'CRATE_PRIO_SIM', 'CRATE_PRIO_STATIC',
    'CRATE_PRIO_VOTING', 'CRATE_RANSAC_MIN_PX', 'CRATE_RANSAC_SIDE_FACTOR',
    'CRATE_ROI_MARGIN_SIDE', 'CRATE_ROI_MAX_FRAC', 'CRATE_SCALE_MAX', 'CRATE_SCALE_MIN',
    'CRATE_SCALE_SPREAD_MAX', 'CRATE_SIDE_RATIO_MAX', 'CRATE_SIDE_RATIO_MIN', 'CRATE_SIM_BATCH',
    'CRATE_SIM_COMPAT_CHUNK', 'CRATE_SIM_DIST_HI', 'CRATE_SIM_DIST_LO', 'CRATE_SIM_MAX_CAND',
    'CRATE_SIM_MAX_PAIRS', 'CRATE_SIM_MIN_ACCEPTED', 'CRATE_SIM_SCORE_MIN_PX',
    'CRATE_SIM_SCORE_SIDE', 'CRATE_SIM_SEED', 'CRATE_SIM_SIDE_HI', 'CRATE_SIM_SIDE_LO',
    'CRATE_SIM_TOP_K', 'CRATE_STEADY_EARLY_MIN', 'DEFAULT_AFTER_GAME', 'DEFAULT_DISPLAY_MODE',
    'DEFAULT_SIDE', 'DELTA_MAX', 'DELTA_TOL', 'DIGITS_MIN', 'DIGITS_RECENT_S', 'DISPLAY_MODES',
    'DISPLAY_MODE_LABELS', 'DROP_ABORT_S', 'DROP_SETTLE_S', 'DT_EMA', 'DT_EMA_NEW', 'DT_MAX',
    'EARLY_EXIT', 'EMPTY_OCC', 'END_EMPTY', 'END_HOLD_S', 'EN_SPLIT', 'EVIDENCE_SIDE',
    'F8_REPEAT_GUARD_S', 'FOCUS_FULL_CHECK_S', 'FOREIGN_BLOB_CHECKS', 'FOREIGN_BRIGHT_S_MIN',
    'FOREIGN_BRIGHT_V_MIN', 'FOREIGN_DARK_S_MAX', 'FOREIGN_DARK_V_MAX', 'FOREIGN_GREY_S_MAX',
    'FOREIGN_GREY_V_MAX', 'FOREIGN_GREY_V_MIN', 'FOREIGN_MIN_EXTENT', 'FOREIGN_WHITE_S_MAX',
    'FOREIGN_WHITE_V_MIN', 'GAME_OVER_CRATES', 'GAME_OVER_S', 'GAME_PANEL_EVERY_S',
    'GAME_PANEL_GONE_S', 'GAME_TIMER_EVERY_S', 'GA_ROOT', 'GLOW_PAD', 'GOLD_ASPECT_EPS', 'GOLD_HI',
    'GOLD_LO', 'GOLD_MAX_ASPECT', 'GOLD_MAX_H', 'GOLD_MAX_W', 'GOLD_MIN_ASPECT', 'GOLD_RATIO_BASE',
    'GOLD_RATIO_FLOOR', 'GRAB_ONCE_POLL_S', 'GRAB_ONCE_RETRIES', 'GRID_POS_FRAC_Y',
    'GRID_POS_MARGIN_PX', 'GRID_POS_SIDE_MARGIN_PX', 'GRID_POS_TOP_PX', 'GRID_ROI_MARGIN',
    'GRID_ROI_PAD_BOTTOM', 'GRID_ROI_PAD_TOP', 'GRID_SMALL_MIN', 'HALF_SCALE', 'HEART_AMB_CONF',
    'HEART_CONF_SCALE', 'HEART_MAX_AREA', 'HEART_MAX_CC', 'HEART_MAX_EXTENT', 'HEART_MIN_AREA',
    'HISTORY_KEEP_S', 'LID_S_MAX', 'LID_V_MAX', 'LID_V_MIN', 'LIVE_ACTIVE_SLEEP_S', 'LIVE_EPS',
    'LIVE_FPS_WINDOW_S', 'LIVE_IDLE_SLEEP_S', 'LIVE_INACTIVE_FPS', 'LIVE_INACTIVE_SLEEP_S',
    'LIVE_JOIN_TIMEOUT_S', 'LIVE_RESUME_PAUSE_S', 'LONELY_NORM', 'LONELY_TAINT_CONF',
    'LOOP_HEARTBEAT_STALE_S', 'LOOT_BIG_MIN', 'LOOT_BIG_PROMOTE_MIN', 'LOOT_EVERY_S',
    'LOOT_FINALIZE_MAX_STALENESS', 'LOOT_MAX_SAMPLES', 'LOOT_MIN_SAMPLES', 'LOOT_SAMPLE_EVERY_S',
    'LOOT_VISIBLE_BLUE', 'LOOT_VISIBLE_GOLD', 'LOOT_VISIBLE_RED', 'LOOT_WIN_DOWN_FRAC',
    'LOOT_WIN_MIN_PX', 'LOOT_WIN_UP_FRAC', 'LOOT_WIN_X_FRAC', 'LOW_CONF', 'LOW_LEVELS',
    'MARGIN_NORM', 'MAX_BURST_S', 'MIN_BURST_S', 'MIN_FPS', 'MIN_HALF', 'MIN_PAIRS',
    'NO_FRAME_SWITCH_S', 'NO_REVEAL_S', 'NSAMP_FULL_FRAMES', 'N_SLOTS', 'OCCLUDED_CONF',
    'OCCUPANCY_HALF_FACTOR', 'OLD_APP_NAME', 'OPEN_BACK_L55', 'OPEN_BACK_OCC', 'OPEN_BLACK_L55',
    'OPEN_BLACK_MV', 'OPEN_BLACK_OCC', 'OPEN_CLOSE_S', 'OPEN_CROP_R55', 'OPEN_CROP_R85',
    'OPEN_DEEP_L55', 'OPEN_DEEP_L85', 'OPEN_DEEP_OCC', 'OPEN_DT_MAX', 'OPEN_FEAT_DARK_V_MAX',
    'OPEN_FEAT_SAT_MIN', 'OPEN_FEAT_SAT_V_MIN', 'OPEN_FLASH_L55', 'OPEN_FLASH_OCC',
    'OPEN_FLASH_SLOTS', 'OPEN_HERO_DARK', 'OPEN_HERO_DARK2', 'OPEN_HERO_DECAY_PER_S',
    'OPEN_HERO_OCC', 'OPEN_HERO_SAT', 'OPEN_HERO_SAT2', 'OPEN_HOLD_S', 'OPEN_OFF', 'OPEN_ON',
    'OPEN_REL_DARK', 'OPEN_REL_L55', 'OPEN_REL_L85', 'OPEN_REL_OCC', 'OPEN_REL_SAT', 'OPEN_TAU_S',
    'OVERLAY_CONF_TRACK', 'OVERLAY_FONT', 'OVERLAY_KEY', 'PAIRING_EPS', 'PAIR_CONF_BASE',
    'PAIR_CONF_SCALE', 'PAIR_CONF_SPAN', 'PANEL_EN_TPL_W', 'PANEL_EVERY_S', 'PANEL_GONE_S',
    'PANEL_MIN', 'PANEL_ON', 'PANEL_ROI_MIN_H', 'PANEL_ROI_MIN_W', 'PANEL_ROI_X0', 'PANEL_ROI_X1',
    'PANEL_ROI_Y0', 'PANEL_ROI_Y1', 'PANEL_SCALES', 'PANEL_TPL_H', 'PANEL_TPL_W', 'PATCH_H',
    'PATCH_SIDE', 'PATCH_W', 'PILL_GAP', 'PILL_H', 'PILL_MIN_W', 'PREFERRED', 'PREVIEW_EVERY',
    'PREVIEW_MIN_FRAMES', 'PROCESS_LIST_TIMEOUT_S', 'RED_HI1', 'RED_HI2', 'RED_LO1', 'RED_LO2',
    'REF_CORNERS', 'REF_H', 'REF_ROW_SIDE', 'REF_ROW_STEP', 'REF_W', 'RETRY_COOLDOWN_S',
    'REVEAL_ENTER_S', 'REVEAL_KEEP_MIN', 'REVEAL_LOOT_MIN', 'REVEAL_LOST_S', 'REVEAL_MIN_FRAMES',
    'ROWS', 'SAMPLE_DUE_FACTOR', 'SCORE_FULL_WEIGHT', 'SCORE_OCCLUDED_FACTOR',
    'SCORE_SUPPORT_WEIGHT', 'SCREEN_FALLBACK_H', 'SCREEN_FALLBACK_W', 'SELECTION_DIGITS_MIN',
    'SESSION_EPS', 'SHUFFLE_END_HOLD_S', 'SIGNAL_EVERY_S', 'SNAP_AREA_MAX', 'SNAP_AREA_MIN',
    'SNAP_DIST_FACTOR', 'SNAP_MIN_PX', 'SNAP_R_FACTOR', 'SNAP_R_MIN', 'SPEED_60', 'START_EMPTY',
    'START_EN_TPL_W', 'START_ROI_H', 'START_ROI_W', 'START_ROI_X0', 'START_ROI_X1', 'START_ROI_Y0',
    'START_ROI_Y1', 'START_SIGNAL_MIN', 'START_TPL_H', 'START_TPL_W', 'START_WHITE_S_MAX',
    'START_WHITE_V_MIN', 'SUPPORT_EPS', 'S_FINE', 'S_FINE_COUNT', 'S_FINE_START', 'S_FINE_STOP',
    'S_LEVELS', 'S_LEVEL_COUNT', 'S_LEVEL_START', 'S_LEVEL_STOP', 'TAINT_CONF', 'TEXT_SPLIT',
    'TEXT_TH', 'TEXT_TH_EN', 'TIMER_DARK_V_MAX', 'TIMER_DIGITS_DARK', 'TIMER_DIGITS_EXTENT',
    'TIMER_END_DARK', 'TIMER_END_EXTENT', 'TIMER_END_GLYPHS', 'TIMER_EVERY_S',
    'TIMER_FALLBACK_DARK', 'TIMER_INV_SCALES', 'TIMER_LABEL_ON', 'TIMER_LABEL_S_MAX',
    'TIMER_LABEL_V_MIN', 'TIMER_MAIN_S_MAX', 'TIMER_MAIN_V_MIN', 'TIMER_ROI_H', 'TIMER_ROI_HALF_W',
    'TIMER_ROI_W', 'TIMER_TITLE_DARK', 'TIMER_TITLE_EXTENT', 'TIMER_TITLE_LABEL_MAX',
    'TITLE_BAND_H', 'TITLE_ON', 'TOPMOST_INTERVAL', 'TOP_CONTENT_FONT', 'TRACKER_MIN_INTERVAL_S',
    'TRIGGER_EPS', 'TRIGGER_REF_H', 'UNCERTAIN_MIN_OCC', 'VIS_BASE', 'VIS_CLEAN', 'VK_ESCAPE',
    'VK_F8', 'WANTS_FPS_ARMED_MAX', 'WANTS_FPS_IDLE', 'WARN_BG', 'WATCHER_END_EPS',
    'WATCH_EVERY_S', 'WAVE_MIN_MARGIN', 'WAVE_MIN_QUALITY', 'WAVE_PAIRS',
    'WINDOW_GOLD_MIN_SAMPLES', 'WINDOW_GOLD_PARTS', 'WINDOW_GOLD_RANK', 'W_ACCEPT', 'W_LONELY',
    'W_STRONG',
))

ALL_MODULES = sorted(set(PUBLIC_NAMES) | {'constants'})


def _resolve(module_name, qualname):
    obj = importlib.import_module(f'darkcarnival.{module_name}')
    for part in qualname.split('.'):
        obj = getattr(obj, part)
    return obj


class PublicApiTests(unittest.TestCase):
    def test_all_key_modules_import(self):
        for name in ALL_MODULES:
            with self.subTest(module=name):
                mod = importlib.import_module(f'darkcarnival.{name}')
                self.assertEqual(mod.__name__, f'darkcarnival.{name}')
        pkg = importlib.import_module('darkcarnival')
        self.assertIsInstance(pkg.__version__, str)
        self.assertRegex(pkg.__version__, r'^\d+\.\d+\.\d+')

    def test_public_function_and_class_names_snapshot(self):
        for module_name, (functions, classes) in PUBLIC_NAMES.items():
            mod = importlib.import_module(f'darkcarnival.{module_name}')
            for name in functions:
                with self.subTest(module=module_name, function=name):
                    self.assertTrue(hasattr(mod, name), f'{module_name}.{name} исчез')
                    obj = getattr(mod, name)
                    self.assertTrue(callable(obj), f'{module_name}.{name} не вызываемый')
                    self.assertTrue(inspect.isfunction(obj),
                                    f'{module_name}.{name} должен быть функцией')
                    self.assertEqual(obj.__module__, f'darkcarnival.{module_name}')
            for name in classes:
                with self.subTest(module=module_name, cls=name):
                    self.assertTrue(hasattr(mod, name), f'{module_name}.{name} исчез')
                    obj = getattr(mod, name)
                    self.assertTrue(inspect.isclass(obj),
                                    f'{module_name}.{name} должен быть классом')
                    self.assertEqual(obj.__module__, f'darkcarnival.{module_name}')

    def test_class_members_snapshot(self):
        for qualified, members in CLASS_MEMBERS.items():
            module_name, cls_name = qualified.split('.')
            cls = _resolve(module_name, cls_name)
            for member in members:
                with self.subTest(cls=qualified, member=member):
                    self.assertTrue(hasattr(cls, member), f'{qualified}.{member} исчез')
                    attr = inspect.getattr_static(cls, member)
                    self.assertTrue(callable(attr) or isinstance(attr, property),
                                    f'{qualified}.{member}: не метод и не свойство')

    def test_dataclass_fields_snapshot(self):
        for qualified, fields in DATACLASS_FIELDS.items():
            module_name, cls_name = qualified.split('.')
            cls = _resolve(module_name, cls_name)
            with self.subTest(cls=qualified):
                self.assertTrue(dataclasses.is_dataclass(cls))
                self.assertEqual(tuple(f.name for f in dataclasses.fields(cls)), fields)

    def test_signatures_snapshot(self):
        for module_name, qualname, expected in SIGNATURES:
            with self.subTest(api=f'{module_name}.{qualname}'):
                func = _resolve(module_name, qualname)
                sig = inspect.signature(func)
                params = list(sig.parameters.values())
                self.assertEqual([p.name for p in params], [e[0] for e in expected],
                                 f'{module_name}.{qualname}: параметры {sig}')
                for param, spec in zip(params, expected):
                    pname, default = spec[0], spec[1]
                    kind = spec[2] if len(spec) > 2 else None
                    with self.subTest(api=f'{module_name}.{qualname}', param=pname):
                        if default is REQUIRED:
                            self.assertIs(param.default, inspect.Parameter.empty)
                        elif default is ANY_STR:
                            self.assertIsInstance(param.default, str)
                            self.assertTrue(param.default)
                        else:
                            self.assertEqual(param.default, default)
                            # Изменяемые умолчания недопустимы.
                            self.assertNotIsInstance(param.default, (list, dict, set))
                        if kind is not None:
                            self.assertEqual(param.kind, kind)

    def test_constants_names_snapshot(self):
        from darkcarnival import constants
        missing = sorted(name for name in CONSTANT_NAMES if not hasattr(constants, name))
        self.assertEqual(missing, [], f'константы исчезли из constants.py: {missing}')
        self.assertEqual(len(CONSTANT_NAMES), 397)

    def test_key_constants_values(self):
        from darkcarnival import constants
        for name, expected in KEY_CONSTANTS.items():
            with self.subTest(constant=name):
                self.assertTrue(hasattr(constants, name))
                self.assertEqual(getattr(constants, name), expected)

    def test_config_schema_public_dunder_all(self):
        from darkcarnival import config_schema
        self.assertEqual(
            list(config_schema.__all__),
            ['AppConfig', 'as_defaults', 'from_dict', 'load_typed', 'to_dict',
             'validate_config'])
        for name in config_schema.__all__:
            self.assertTrue(hasattr(config_schema, name))

    def test_logging_setup_constants(self):
        from darkcarnival import logging_setup
        self.assertEqual(logging_setup.LOGGER_NAME, 'darkcarnival')
        self.assertEqual(logging_setup.LOG_DIR_NAME, 'logs')
        self.assertEqual(logging_setup.LOG_FILE_NAME, 'darkcarnival.log')
        self.assertEqual(logging_setup.LOG_FORMAT,
                         '%(asctime)s | %(levelname)s | %(name)s | %(message)s')
        self.assertEqual(logging_setup.DATE_FORMAT, '%Y-%m-%d %H:%M:%S')
        self.assertEqual(logging_setup.resolve_level('DEBUG'), logging.DEBUG)
        self.assertEqual(logging_setup.resolve_level('warning'), logging.WARNING)
        self.assertIs(logging_setup.get_logger(), logging.getLogger('darkcarnival'))
        self.assertTrue(logging_setup.log_path().endswith('darkcarnival.log'))

    # ---- функциональный smoke критичных точек входа -------------------

    def test_smoke_config_and_schema_defaults(self):
        from darkcarnival import config_schema
        cfg = config.default_config()
        self.assertIsInstance(cfg, dict)
        self.assertEqual(cfg['version'], 3)
        self.assertEqual(config_schema.to_dict(config_schema.as_defaults()), cfg)
        self.assertEqual(config_schema.from_dict(None), config_schema.as_defaults())
        self.assertEqual(config_schema.validate_config(None), config_schema.as_defaults())

    def test_smoke_config_load_and_save_without_touching_real_appdata(self):
        with tempfile.TemporaryDirectory(prefix='dc_api_smoke_') as td, \
                tempfile.TemporaryDirectory(prefix='dc_api_old_') as old:
            with mock.patch.object(config, 'data_dir', return_value=td), \
                    mock.patch.object(config, 'old_data_dir', return_value=old):
                base = td
                self.assertEqual(config.load(base), config.default_config())
                cfg = config.default_config()
                cfg['fps'] = 42
                config.save(base, cfg)
                self.assertEqual(config.load(base)['fps'], 42)

    def test_smoke_vision_trigger_and_watcher_constructors(self):
        import numpy as np
        from darkcarnival import constants, session, shuffle, crate_tracker, trigger, vision, watcher
        cfg = config.default_config()
        grid = vision.Grid.from_config(cfg, 1440, 810)
        self.assertEqual(grid.slots.shape, (constants.N_SLOTS, 2))
        zeros = np.zeros((810, 1440, 3), dtype=np.uint8)
        ev = vision.Evidence(zeros, grid)
        gold, red, blue = vision.loot_metrics(ev)
        self.assertEqual((len(gold), len(red), len(blue)), (24, 24, 24))
        self.assertEqual(vision.loot_visible(gold, red, blue).shape, (24,))
        self.assertEqual(ev.occupancy().shape, (24,))
        self.assertEqual(vision.start_signal_score(zeros), 0.0)
        self.assertIs(vision.start_signal(zeros), False)
        self.assertEqual(trigger.timer_state(zeros), trigger.OTHER)
        self.assertIsInstance(trigger.panel_score(zeros), float)
        self.assertFalse(trigger.panel_visible(zeros))

        t = trigger.GameTrigger()
        self.assertEqual(t.stage, trigger.IDLE)
        self.assertTrue(t.due(0.0))

        w = watcher.Watcher(grid, dict(cfg), simulate=True, background=True)
        self.assertEqual(w.stage, trigger.IDLE)
        self.assertEqual(w.wants_fps(), constants.WANTS_FPS_IDLE)
        self.assertIs(w.paused, False)
        self.assertIs(w.mouse_locked, False)
        self.assertIsInstance(w.result(), session.Result)

        s = session.Session(grid, dict(cfg), simulate=True)
        self.assertIsInstance(s.result(), session.Result)
        self.assertEqual(s.bursts_expected(), cfg['bursts_per_game'])

        d = shuffle.BurstDecoder(grid)
        self.assertIsInstance(d.quality(), float)
        self.assertEqual(d.quality(), 0.0)

        ct = crate_tracker.CrateTracker(grid)
        self.assertIsInstance(ct.state, crate_tracker.TrackerState)
        self.assertEqual(ct.state.count, 0)

    def test_smoke_updater_pure_functions(self):
        from darkcarnival import updater
        self.assertEqual(updater.parse_version('v1.3.1'), (1, 3, 1))
        self.assertEqual(updater.parse_version('1.2.4'), (1, 2, 4))
        self.assertIs(updater.is_newer('1.3.2', '1.3.1'), True)
        self.assertIs(updater.is_newer('1.3.1', '1.3.1'), False)
        self.assertIsNone(updater.format_update_notice(None))
        self.assertIsNone(updater.format_update_notice(updater.UpdateInfo(current='1.0.0')))
        notice = updater.format_update_notice(updater.UpdateInfo(
            current='1.0.0', latest='1.2.0', url='https://example.com', available=True))
        self.assertIsInstance(notice, str)
        self.assertIn('1.2.0', notice)
        self.assertIn('https://example.com', notice)

    def test_smoke_safe_ops_wrappers(self):
        from darkcarnival import safe_ops

        class _Log:
            def __init__(self):
                self.calls = []

            def exception(self, *args, **kwargs):
                self.calls.append((args, kwargs))

            def warning(self, *args, **kwargs):
                self.calls.append((args, kwargs))

        log = _Log()
        self.assertEqual(safe_ops.safe_call(lambda a, b=10: a + b, 5, b=7), 12)
        self.assertEqual(len(log.calls), 0)
        self.assertEqual(safe_ops.safe_call(lambda: 1 / 0, default='fallback', log=log),
                         'fallback')
        self.assertEqual(
            safe_ops.safe_call(lambda: (_ for _ in ()).throw(ValueError('x')),
                               default=123, log=log), 123)
        self.assertEqual(len(log.calls), 2)
        self.assertEqual(safe_ops.safe_call(lambda: None, default='unused', log=log), None)
        self.assertEqual(len(log.calls), 2)

    def test_smoke_safe_ops_os_wrappers_fail_safe(self):
        from darkcarnival import capture, safe_ops

        class _Log:
            def __init__(self):
                self.calls = []

            def exception(self, *args, **kwargs):
                self.calls.append((args, kwargs))

            def warning(self, *args, **kwargs):
                self.calls.append((args, kwargs))

        log = _Log()
        with mock.patch.object(safe_ops, 'logger', log):
            with mock.patch.object(capture, 'find_game_window',
                                   side_effect=OSError('win32 down')):
                self.assertIsNone(safe_ops.safe_find_game_window('Dota 2'))
            with mock.patch.object(capture, 'game_presence',
                                   side_effect=OSError('win32 down')):
                self.assertEqual(safe_ops.safe_game_presence('Dota 2'), 'none')
            with mock.patch.object(capture, 'window_active',
                                   side_effect=OSError('win32 down')):
                self.assertIs(safe_ops.safe_window_active(123), False)
            with mock.patch.object(config, 'load', side_effect=OSError('broken')):
                self.assertEqual(safe_ops.safe_load_config(None), config.default_config())
            with mock.patch.object(config, 'save', side_effect=OSError('disk full')):
                self.assertIs(safe_ops.safe_save_config(None, {}), False)
        self.assertEqual(len(log.calls), 5)


if __name__ == '__main__':
    unittest.main()
