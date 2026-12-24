"""Тесты типизированной схемы config.json и аннотаций ключевых модулей."""
import json
import os
import tempfile
import typing
import unittest
from typing import Any, Mapping
from unittest import mock

import numpy as np

from darkcarnival import config, config_schema as schema


class ConfigSchemaTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = self._td.name
        self.base = os.path.join(self.tmp, 'program')
        os.makedirs(self.base, exist_ok=True)
        roaming = os.path.join(self.tmp, 'roaming')
        self.user_dir = os.path.join(roaming, config.APP_NAME)
        self.user_config = os.path.join(self.user_dir, config.CONFIG_NAME)
        self.old_dir = os.path.join(roaming, config.OLD_APP_NAME)
        self.old_config = os.path.join(self.old_dir, config.CONFIG_NAME)
        # Изолируем от реального %APPDATA% пользователя (как в test_config.py).
        for attr, value in (('data_dir', self.user_dir),
                            ('old_data_dir', self.old_dir)):
            patcher = mock.patch.object(config, attr, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _write_json(self, path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _write_text(self, path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)

    # ---- defaults -----------------------------------------------------

    def test_defaults_match_runtime_default_config(self):
        runtime = config.default_config()
        defaults = schema.as_defaults()
        as_dict = schema.to_dict(defaults)
        self.assertEqual(as_dict, runtime)
        self.assertEqual(list(as_dict.keys()), list(runtime.keys()))
        self.assertEqual(set(schema.AppConfig.__dataclass_fields__), set(runtime))
        for key, value in runtime.items():
            with self.subTest(key=key):
                self.assertEqual(getattr(defaults, key), value)
        self.assertIsInstance(defaults.corners, list)
        self.assertIsInstance(defaults.loot_counts, dict)

    def test_as_defaults_returns_independent_copies(self):
        a = schema.as_defaults()
        b = schema.as_defaults()
        a.corners[0][0] = -1.0
        a.corners.append([0.0, 0.0])
        a.loot_counts['big'] = 99
        runtime = config.default_config()
        self.assertEqual(b.corners, runtime['corners'])
        self.assertEqual(b.loot_counts, runtime['loot_counts'])
        self.assertEqual(schema.to_dict(schema.as_defaults()), runtime)

    # ---- from_dict / validate_config ----------------------------------

    def test_from_dict_none_empty_and_non_mapping_use_defaults(self):
        for raw in (None, {}, [], [1, 2], 'garbage', 42, True, 3.5):
            with self.subTest(raw=raw):
                self.assertEqual(schema.from_dict(raw), schema.as_defaults())

    def test_from_dict_partial_keeps_valid_and_defaults_rest(self):
        cfg = schema.from_dict({'fps': 144, 'check_updates': False})
        runtime = config.default_config()
        self.assertEqual(cfg.fps, 144)
        self.assertIs(cfg.check_updates, False)
        for key, value in runtime.items():
            if key not in ('fps', 'check_updates'):
                with self.subTest(key=key):
                    self.assertEqual(getattr(cfg, key), value)

    def test_from_dict_all_valid_fields(self):
        corners = [[400.5, 100.0], [1030.0, 102.0],
                   [270.0, 440.0], [1165.5, 438.0]]
        data = {
            'version': 3,
            'window_title': 'Dota 2 — тест',
            'fps': 144,
            'capture': 'mss',
            'client_w': 1920,
            'client_h': 1080,
            'corners': corners,
            'lock_mouse': False,
            'max_mouse_lock_s': 45,
            'bursts_per_game': 3,
            'after_game': ' MENU ',
            'close_after_unlock_s': 12,
            'background': False,
            'display_mode': 'overlay',
            'loot_counts': {'big': 5, 'heart': 2},
            'grid_x': -1920,
            'grid_y': 40,
            'check_updates': False,
        }
        cfg = schema.from_dict(data)
        expected = dict(data)
        expected['after_game'] = 'menu'
        expected['max_mouse_lock_s'] = 45.0
        expected['close_after_unlock_s'] = 12.0
        self.assertEqual(schema.to_dict(cfg), expected)
        self.assertEqual(cfg.corners, corners)
        self.assertEqual(cfg.loot_counts, {'big': 5, 'heart': 2})

    def test_from_dict_unknown_keys_ignored(self):
        cfg = schema.from_dict({
            'version': 3, 'fps': 90, 'unknown_key': True, 'another': [1, 2],
        })
        self.assertEqual(cfg.fps, 90)
        as_dict = schema.to_dict(cfg)
        self.assertNotIn('unknown_key', as_dict)
        self.assertNotIn('another', as_dict)
        self.assertEqual(set(as_dict), set(config.default_config()))

    def test_display_mode_normalized_like_runtime_helper(self):
        for raw, expected in (
                ('window', 'window'), ('overlay', 'overlay'), ('both', 'both'),
                ('WINDOW', 'both'), (' overlay ', 'both'), ('bogus', 'both'),
                ('', 'both'), (None, 'both'), (1, 'both'), ([], 'both'),
                ({}, 'both')):
            with self.subTest(raw=raw):
                self.assertEqual(
                    schema.from_dict({'display_mode': raw}).display_mode,
                    expected)
                self.assertEqual(
                    schema.from_dict({'display_mode': raw}).display_mode,
                    config._display_mode({'display_mode': raw}))

    def test_after_game_normalized_like_runtime_helper(self):
        for raw, expected in (
                ('wait', 'wait'), (' exit ', 'exit'), ('MENU', 'menu'),
                ('Wait', 'wait'), ('menu', 'menu')):
            with self.subTest(raw=raw):
                cfg = schema.from_dict({'version': 3, 'after_game': raw})
                self.assertEqual(cfg.after_game, expected)
                self.assertEqual(
                    cfg.after_game,
                    config._after_game_mode({'after_game': raw}))

    def test_after_game_invalid_falls_back_to_wait(self):
        for bad in ('bogus', '', None, 0, 1, [], {}, 'exit!', 'wait '):
            with self.subTest(after_game=bad):
                cfg = schema.from_dict({'version': 3, 'after_game': bad})
                self.assertEqual(cfg.after_game, 'wait')
                self.assertEqual(
                    cfg.after_game,
                    config._after_game_mode({'after_game': bad}))

    # ---- old config migration (version < 3) ---------------------------

    def test_old_config_version_migration_matches_runtime(self):
        raw = {
            'version': 2,
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'grid_x': 42,
            'unknown_key': True,
        }
        cfg = schema.from_dict(raw)
        self.assertEqual(cfg.version, 3)
        self.assertEqual(cfg.after_game, 'wait')
        self.assertEqual(cfg.max_mouse_lock_s, 30.0)
        self.assertEqual(cfg.fps, 144)
        self.assertEqual(cfg.grid_x, 42)
        self.assertNotIn('unknown_key', schema.to_dict(cfg))
        # Сверяем с реальным config.load на том же файле.
        self._write_json(self.user_config, raw)
        loaded = config.load(self.base)
        self.assertEqual(schema.to_dict(cfg), loaded)

    def test_missing_version_treated_as_old(self):
        cfg = schema.from_dict({
            'after_game': 'exit', 'max_mouse_lock_s': 25.0,
        })
        self.assertEqual(cfg.after_game, 'wait')
        self.assertEqual(cfg.max_mouse_lock_s, 30.0)
        self.assertEqual(cfg.version, 3)

    def test_version_3_values_preserved(self):
        cfg = schema.from_dict({
            'version': 3,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'display_mode': 'window',
        })
        self.assertEqual(cfg.version, 3)
        self.assertEqual(cfg.after_game, 'exit')
        self.assertEqual(cfg.max_mouse_lock_s, 25.0)
        self.assertEqual(cfg.display_mode, 'window')

    def test_old_version_keeps_menu_and_other_limits(self):
        cfg = schema.from_dict({
            'version': 2, 'after_game': 'MENU', 'max_mouse_lock_s': 10.5,
        })
        self.assertEqual(cfg.after_game, 'menu')
        self.assertEqual(cfg.max_mouse_lock_s, 10.5)

    def test_non_numeric_version_does_not_crash_from_dict(self):
        # Мусор в version не роняет from_dict; он трактуется как старая версия
        # (version < 3 -> миграции). Числовая строка '3' и version >= 3
        # считаются актуальными, как в config._apply_loaded.
        cases = (
            ('abc', True), ('3', False), (None, True), ([], True),
            ({}, True), (0, True), ('', True), (2.9, True),
            (float('nan'), True), (4, False), (3, False),
        )
        for bad, legacy in cases:
            with self.subTest(version=bad):
                cfg = schema.from_dict({
                    'version': bad, 'fps': 144, 'after_game': 'exit',
                    'max_mouse_lock_s': 25.0,
                })
                self.assertEqual(cfg.version, 3)
                self.assertEqual(cfg.fps, 144)
                if legacy:
                    self.assertEqual(cfg.after_game, 'wait')
                    self.assertEqual(cfg.max_mouse_lock_s, 30.0)
                else:
                    self.assertEqual(cfg.after_game, 'exit')
                    self.assertEqual(cfg.max_mouse_lock_s, 25.0)

    # ---- wrong types fall back to defaults -----------------------------

    def test_wrong_types_fall_back_to_defaults(self):
        runtime = config.default_config()
        cases = [
            ({'fps': 'fast'}, 'fps', runtime['fps']),
            ({'fps': True}, 'fps', runtime['fps']),
            ({'fps': 60.5}, 'fps', runtime['fps']),
            ({'window_title': 123}, 'window_title', runtime['window_title']),
            ({'capture': None}, 'capture', runtime['capture']),
            ({'capture': 1}, 'capture', runtime['capture']),
            ({'client_w': '1920'}, 'client_w', runtime['client_w']),
            ({'client_h': False}, 'client_h', runtime['client_h']),
            ({'lock_mouse': 'yes'}, 'lock_mouse', runtime['lock_mouse']),
            ({'lock_mouse': 0}, 'lock_mouse', runtime['lock_mouse']),
            ({'max_mouse_lock_s': 'x'}, 'max_mouse_lock_s',
             runtime['max_mouse_lock_s']),
            ({'max_mouse_lock_s': True}, 'max_mouse_lock_s',
             runtime['max_mouse_lock_s']),
            ({'max_mouse_lock_s': float('nan')}, 'max_mouse_lock_s',
             runtime['max_mouse_lock_s']),
            ({'max_mouse_lock_s': float('inf')}, 'max_mouse_lock_s',
             runtime['max_mouse_lock_s']),
            ({'max_mouse_lock_s': 10 ** 400}, 'max_mouse_lock_s',
             runtime['max_mouse_lock_s']),
            ({'bursts_per_game': '7'}, 'bursts_per_game',
             runtime['bursts_per_game']),
            ({'bursts_per_game': 7.0}, 'bursts_per_game',
             runtime['bursts_per_game']),
            ({'close_after_unlock_s': None}, 'close_after_unlock_s',
             runtime['close_after_unlock_s']),
            ({'background': 1}, 'background', runtime['background']),
            ({'background': 0}, 'background', runtime['background']),
            ({'display_mode': 1}, 'display_mode', runtime['display_mode']),
            ({'grid_x': '10'}, 'grid_x', runtime['grid_x']),
            ({'grid_y': 2.5}, 'grid_y', runtime['grid_y']),
            ({'grid_x': True}, 'grid_x', runtime['grid_x']),
            ({'check_updates': 'false'}, 'check_updates',
             runtime['check_updates']),
            ({'check_updates': 0}, 'check_updates', runtime['check_updates']),
            ({'corners': 'bad'}, 'corners', runtime['corners']),
            ({'corners': [[0, 0], [1, 0], [0, 1]]}, 'corners',
             runtime['corners']),
            ({'corners': [[0, 0], [1, 0], [0, 1], [1, 'x']]}, 'corners',
             runtime['corners']),
            ({'corners': [[0, 0], [1, 0], [0, 1], [float('nan'), 1]]},
             'corners', runtime['corners']),
            ({'corners': [[0, 0], [1, 0], [0, 1], [float('inf'), 1]]},
             'corners', runtime['corners']),
            ({'corners': None}, 'corners', runtime['corners']),
            ({'loot_counts': []}, 'loot_counts', runtime['loot_counts']),
            ({'loot_counts': 'x'}, 'loot_counts', runtime['loot_counts']),
            ({'loot_counts': None}, 'loot_counts', runtime['loot_counts']),
            ({'loot_counts': {'big': '5', 'heart': None}}, 'loot_counts',
             runtime['loot_counts']),
            ({'loot_counts': {'big': True, 'heart': 1.0}}, 'loot_counts',
             runtime['loot_counts']),
            ({'loot_counts': {'big': 3}}, 'loot_counts',
             {'big': 3, 'heart': 1}),
            ({'loot_counts': {'heart': 0}}, 'loot_counts',
             {'big': 12, 'heart': 0}),
            ({'loot_counts': {'big': 3, 'heart': 2, 'extra': 9}},
             'loot_counts', {'big': 3, 'heart': 2}),
        ]
        for raw, field, expected in cases:
            with self.subTest(field=field, raw=raw):
                cfg = schema.from_dict(raw)
                self.assertEqual(getattr(cfg, field), expected)
                self.assertEqual(schema.to_dict(cfg)[field], expected)
                # to_dict всегда JSON-сериализуем (без NaN/Infinity).
                json.dumps(schema.to_dict(cfg))

    def test_corners_valid_ints_and_tuples_normalized_to_floats(self):
        cfg = schema.from_dict({
            'corners': ((0, 0), (1, 0), (0, 1), (1, 1)),
        })
        self.assertEqual(cfg.corners,
                         [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        self.assertIsInstance(cfg.corners[0][0], float)
        self.assertIsInstance(cfg.corners[-1][-1], float)
        # Мутация результата не портит умолчания.
        cfg.corners[0][0] = 999.0
        self.assertEqual(schema.as_defaults().corners,
                         config.default_config()['corners'])

    def test_validate_config_matches_from_dict(self):
        raw = {
            'version': 3, 'fps': 120, 'display_mode': 'nope', 'bogus': 1,
            'lock_mouse': 'bad', 'loot_counts': {'big': 4},
        }
        self.assertEqual(schema.validate_config(raw), schema.from_dict(raw))
        self.assertEqual(schema.validate_config(None), schema.as_defaults())
        self.assertEqual(schema.validate_config({}), schema.as_defaults())

    # ---- roundtrip -----------------------------------------------------

    def test_roundtrip_to_dict_from_dict_and_json(self):
        raw = {
            'version': 3,
            'window_title': 'Dota 2',
            'fps': 75,
            'capture': 'bettercam',
            'client_w': 1600,
            'client_h': 900,
            'corners': [[300.0, 80.0], [1100.0, 82.0],
                        [250.0, 420.0], [1250.0, 418.0]],
            'lock_mouse': False,
            'max_mouse_lock_s': 20.5,
            'bursts_per_game': 5,
            'after_game': 'menu',
            'close_after_unlock_s': 45.0,
            'background': False,
            'display_mode': 'window',
            'loot_counts': {'big': 9, 'heart': 2},
            'grid_x': 15,
            'grid_y': None,
            'check_updates': False,
        }
        cfg = schema.from_dict(raw)
        as_dict = schema.to_dict(cfg)
        self.assertEqual(as_dict, raw)
        self.assertEqual(json.loads(json.dumps(as_dict, ensure_ascii=False)),
                         as_dict)
        self.assertEqual(schema.from_dict(as_dict), cfg)
        self.assertEqual(schema.to_dict(schema.from_dict(as_dict)), as_dict)
        # to_dict возвращает копию: правка словаря не меняет AppConfig.
        as_dict['corners'][0][0] = -1.0
        as_dict['loot_counts']['big'] = 100
        self.assertEqual(cfg.corners[0][0], 300.0)
        self.assertEqual(cfg.loot_counts['big'], 9)

    def test_roundtrip_runtime_default_config(self):
        runtime = config.default_config()
        self.assertEqual(schema.to_dict(schema.from_dict(runtime)), runtime)

    # ---- load_typed ----------------------------------------------------

    def test_load_typed_no_file_returns_defaults(self):
        cfg = schema.load_typed(self.base)
        self.assertEqual(cfg, schema.as_defaults())
        self.assertEqual(schema.to_dict(cfg), config.default_config())
        self.assertFalse(os.path.exists(self.user_config))

    def test_load_typed_reads_user_config_and_normalizes(self):
        self._write_json(self.user_config, {
            'version': 3,
            'fps': 144,
            'window_title': 'Дота 2',
            'display_mode': 'overlay',
            'after_game': ' Exit ',
            'max_mouse_lock_s': 25.0,
            'bursts_per_game': 4,
            'close_after_unlock_s': 10,
            'background': False,
            'loot_counts': {'big': 7, 'heart': 2},
            'grid_x': 123,
            'grid_y': -5,
            'check_updates': False,
            'lock_mouse': 'bad-type',
            'unknown_key': True,
        })
        cfg = schema.load_typed(self.base)
        self.assertEqual(cfg.version, 3)
        self.assertEqual(cfg.fps, 144)
        self.assertEqual(cfg.window_title, 'Дота 2')
        self.assertEqual(cfg.display_mode, 'overlay')
        self.assertEqual(cfg.after_game, 'exit')
        self.assertEqual(cfg.max_mouse_lock_s, 25.0)
        self.assertEqual(cfg.bursts_per_game, 4)
        self.assertEqual(cfg.close_after_unlock_s, 10.0)
        self.assertIs(cfg.background, False)
        self.assertEqual(cfg.loot_counts, {'big': 7, 'heart': 2})
        self.assertEqual(cfg.grid_x, 123)
        self.assertEqual(cfg.grid_y, -5)
        self.assertIs(cfg.check_updates, False)
        # Неверный тип lock_mouse -> умолчание True (в файле осталось 'bad-type').
        self.assertIs(cfg.lock_mouse, True)
        self.assertNotIn('unknown_key', schema.to_dict(cfg))
        self.assertEqual(cfg, schema.from_dict(config.load(self.base)))

    def test_load_typed_old_version_file_migrates_like_config_load(self):
        raw = {
            'version': 2,
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'grid_x': 42,
            'unknown_key': True,
        }
        self._write_json(self.user_config, raw)
        # config.load на этом файле не падает и делает те же миграции.
        runtime = config.load(self.base)
        cfg = schema.load_typed(self.base)
        self.assertEqual(cfg.version, 3)
        self.assertEqual(cfg.after_game, 'wait')
        self.assertEqual(cfg.max_mouse_lock_s, 30.0)
        self.assertEqual(cfg.fps, 144)
        self.assertEqual(cfg.grid_x, 42)
        self.assertNotIn('unknown_key', schema.to_dict(cfg))
        self.assertEqual(schema.to_dict(cfg), runtime)

    def test_load_typed_missing_version_file_migrates(self):
        self._write_json(self.user_config, {
            'after_game': 'exit', 'max_mouse_lock_s': 25.0, 'fps': 90,
        })
        cfg = schema.load_typed(self.base)
        self.assertEqual(cfg.version, 3)
        self.assertEqual(cfg.after_game, 'wait')
        self.assertEqual(cfg.max_mouse_lock_s, 30.0)
        self.assertEqual(cfg.fps, 90)

    def test_load_typed_garbage_files_fall_back_to_defaults(self):
        self._write_text(self.user_config, '{broken json')
        self.assertEqual(schema.load_typed(self.base), schema.as_defaults())

        self._write_json(self.user_config, [1, 2, 3])
        self.assertEqual(schema.load_typed(self.base), schema.as_defaults())

        self._write_json(self.user_config, 'just a string')
        self.assertEqual(schema.load_typed(self.base), schema.as_defaults())

        # Валидный JSON-словарь, но все поля неверных типов/неизвестные.
        self._write_json(self.user_config, {
            'version': 3,
            'window_title': 123,
            'fps': 'fast',
            'capture': None,
            'client_w': '1440',
            'client_h': [],
            'corners': 'nope',
            'lock_mouse': 'yes',
            'max_mouse_lock_s': 'slow',
            'bursts_per_game': {},
            'after_game': [],
            'close_after_unlock_s': '60',
            'background': 0,
            'display_mode': 42,
            'loot_counts': 'oops',
            'grid_x': 'x',
            'grid_y': 'y',
            'check_updates': 'no',
            'unknown_key': {'nested': True},
        })
        self.assertEqual(schema.load_typed(self.base), schema.as_defaults())

    def test_load_typed_non_numeric_version_file_falls_back_to_defaults(self):
        # config.load на таком файле бросает ValueError (существующее
        # поведение); типизированный загрузчик не должен падать.
        self._write_json(self.user_config, {'version': 'abc', 'fps': 144})
        with self.assertRaises(ValueError):
            config.load(self.base)
        self.assertEqual(schema.load_typed(self.base), schema.as_defaults())

    def test_load_typed_old_user_dir_migrated_to_typed(self):
        self._write_json(self.old_config, {
            'version': 2,
            'fps': 120,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'display_mode': 'window',
            'check_updates': False,
            'unknown_key': True,
        })
        with open(self.old_config, 'rb') as f:
            old_before = f.read()
        cfg = schema.load_typed(self.base)
        self.assertEqual(cfg.fps, 120)
        self.assertEqual(cfg.after_game, 'wait')
        self.assertEqual(cfg.max_mouse_lock_s, 30.0)
        self.assertEqual(cfg.display_mode, 'window')
        self.assertIs(cfg.check_updates, False)
        self.assertTrue(os.path.isfile(self.user_config))
        with open(self.old_config, 'rb') as f:
            self.assertEqual(f.read(), old_before)
        with open(self.user_config, 'r', encoding='utf-8') as f:
            migrated = json.load(f)
        self.assertEqual(migrated['version'], 3)
        self.assertEqual(migrated['fps'], 120)
        self.assertEqual(migrated['after_game'], 'wait')

    def test_load_typed_legacy_file_in_base_dir(self):
        legacy_path = os.path.join(self.base, config.CONFIG_NAME)
        self._write_json(legacy_path, {
            'version': 2,
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'display_mode': 'overlay',
        })
        cfg = schema.load_typed(self.base)
        self.assertEqual(cfg.fps, 144)
        self.assertEqual(cfg.after_game, 'wait')
        self.assertEqual(cfg.max_mouse_lock_s, 30.0)
        self.assertEqual(cfg.display_mode, 'overlay')
        self.assertEqual(cfg.version, 3)
        self.assertTrue(os.path.isfile(self.user_config))
        with open(self.user_config, 'r', encoding='utf-8') as f:
            migrated = json.load(f)
        self.assertEqual(migrated['version'], 3)
        self.assertEqual(migrated['fps'], 144)
        self.assertEqual(migrated['display_mode'], 'overlay')
        self.assertEqual(cfg, schema.from_dict(config.load(self.base)))


class AnnotationSanityTests(unittest.TestCase):
    """Проверка, что новые аннотации импортируются и разрешаются без NameError."""

    def test_config_annotations_resolve(self):
        expected_returns = {
            config.default_config: dict[str, Any],
            config._after_game_mode: str,
            config._display_mode: str,
            config._display_mode_label: str,
            config._cycle_display_mode: str,
            config._user_data_dir: str,
            config.data_dir: str,
            config.old_data_dir: str,
            config.config_path: str,
            config._read_config: dict[str, Any] | None,
            config._apply_loaded: type(None),
            config.load: dict[str, Any],
            config.save: type(None),
        }
        for func, expected in expected_returns.items():
            with self.subTest(func=func.__name__):
                hints = typing.get_type_hints(func)
                self.assertEqual(hints['return'], expected)
        self.assertEqual(typing.get_type_hints(config.config_path)['base_dir'],
                         str | None)
        self.assertEqual(typing.get_type_hints(config.load)['base_dir'],
                         str | None)
        self.assertEqual(typing.get_type_hints(config._after_game_mode)['cfg'],
                         Mapping[str, Any] | None)
        self.assertEqual(typing.get_type_hints(config._apply_loaded)['data'],
                         Mapping[str, Any])
        self.assertEqual(typing.get_type_hints(config.save)['cfg'],
                         Mapping[str, Any])

    def test_capture_annotations_resolve(self):
        from darkcarnival import capture

        find_hints = typing.get_type_hints(capture.find_game_window)
        self.assertEqual(find_hints['return'],
                         tuple[int, int, int, int, int] | None)
        self.assertEqual(find_hints['title_part'], str)
        self.assertEqual(
            typing.get_type_hints(capture.game_presence)['return'], str)
        for func in (capture.window_active, capture.window_present):
            hints = typing.get_type_hints(func)
            self.assertEqual(hints['return'], bool)
            self.assertIn('hwnd', hints)
        init_hints = typing.get_type_hints(capture.ScreenCapture.__init__)
        self.assertEqual(init_hints['region'], tuple[int, int, int, int])
        self.assertEqual(init_hints['fps'], int)
        self.assertEqual(init_hints['return'], type(None))
        self.assertEqual(
            typing.get_type_hints(capture.ScreenCapture.start)['return'],
            capture.ScreenCapture)
        self.assertEqual(
            typing.get_type_hints(capture.ScreenCapture.latest_with_seq)['return'],
            tuple[np.ndarray | None, int, float])
        self.assertEqual(
            typing.get_type_hints(capture.ScreenCapture.stop)['return'],
            type(None))
        self.assertEqual(typing.get_type_hints(capture.grab_once)['return'],
                         np.ndarray)
        self.assertEqual(typing.get_type_hints(capture.backend_name)['return'],
                         str)
        self.assertEqual(typing.get_type_hints(capture.screen_size)['return'],
                         tuple[int, int])
        for obj in (capture._as_hwnd, capture._unraisable,
                    capture.ScreenCapture._commit_frame,
                    capture.ScreenCapture._make_runner,
                    capture.ScreenCapture._loop_context,
                    capture.ScreenCapture._active_stop,
                    capture.ScreenCapture._set_error,
                    capture.ScreenCapture._set_backend,
                    capture.ScreenCapture.alive):
            with self.subTest(obj=obj):
                self.assertTrue(typing.get_type_hints(obj))

    def test_vision_annotations_resolve(self):
        from darkcarnival import vision

        self.assertEqual(typing.get_type_hints(vision.start_signal)['return'],
                         bool)
        self.assertEqual(
            typing.get_type_hints(vision.start_signal_score)['return'], float)
        self.assertEqual(typing.get_type_hints(vision.loot_metrics)['return'],
                         tuple[np.ndarray, np.ndarray, np.ndarray])
        self.assertEqual(typing.get_type_hints(vision.loot_visible)['return'],
                         np.ndarray)
        from_cfg = typing.get_type_hints(vision.Grid.from_config)
        self.assertEqual(from_cfg['return'], vision.Grid)
        self.assertEqual(from_cfg['cfg'], Mapping[str, Any])
        self.assertEqual(typing.get_type_hints(vision.Grid.__init__)['return'],
                         type(None))
        self.assertEqual(
            typing.get_type_hints(vision.LootAccumulator.__init__)['n_big'], int)
        self.assertEqual(
            typing.get_type_hints(vision.LootAccumulator.classify)['return'],
            tuple[list[str], float, list[float]])
        self.assertEqual(
            typing.get_type_hints(vision.Evidence.box_mean)['return'],
            np.ndarray)
        grid_hints = typing.get_type_hints(vision.Grid)
        for attr in ('corners', 'w', 'h', 'H', 'slots', 'row_side', 'side',
                     'roi', 'k', 'small_w', 'small_h'):
            with self.subTest(attr=attr):
                self.assertIn(attr, grid_hints)
        self.assertIn('map', typing.get_type_hints(vision.Evidence))
        self.assertIn('median', typing.get_type_hints(vision.LootAccumulator))
        for obj in (vision.grid_homography, vision._apply,
                    vision._cc_with_stats, vision.Grid.to_small,
                    vision.Grid.side_at_y, vision.Evidence.__init__,
                    vision.Evidence._box_indices, vision.Evidence.box_mean_at,
                    vision.Evidence.occupancy, vision._loot_metrics_slow,
                    vision.loot_patches, vision.patch_metrics,
                    vision._patch_metrics_full, vision.bag_anchor,
                    vision.lid_mask, vision.snap_to_lid,
                    vision.LootAccumulator.feed_frame,
                    vision.LootAccumulator.finalize,
                    vision.LootAccumulator.sample_due,
                    vision.LootAccumulator._big_threshold,
                    vision._window_gold, vision._clean_fraction):
            with self.subTest(obj=obj):
                self.assertTrue(typing.get_type_hints(obj))

    def test_overlay_annotations_resolve(self):
        from darkcarnival import overlay

        self.assertEqual(typing.get_type_hints(overlay.marker_specs)['return'],
                         list[dict[str, Any]])
        self.assertEqual(typing.get_type_hints(overlay.draw_markers)['return'],
                         int)
        self.assertEqual(typing.get_type_hints(overlay.conf_color)['return'],
                         str)
        self.assertEqual(typing.get_type_hints(overlay.conf_text)['return'],
                         str)
        self.assertEqual(typing.get_type_hints(overlay.conf_key)['return'],
                         tuple[float, str] | None)
        self.assertEqual(
            typing.get_type_hints(overlay.OverlayWindow.__init__)['return'],
            type(None))
        self.assertEqual(
            typing.get_type_hints(overlay.OverlayWindow.place_region)['region'],
            tuple[float, float, float, float])
        self.assertEqual(
            typing.get_type_hints(overlay.OverlayWindow.render)['return'],
            bool)
        self.assertIn('cv', typing.get_type_hints(overlay.OverlayWindow))
        for name in ('_apply_styles', 'place_region', 'show', 'hide',
                     'destroy', '_keep_on_top', 'render'):
            with self.subTest(method=name):
                hints = typing.get_type_hints(
                    getattr(overlay.OverlayWindow, name))
                self.assertIn('return', hints)
        for obj in (overlay._ex_style_flags, overlay._hwnd_of,
                    overlay._apply_ex_style, overlay._exclude_from_capture,
                    overlay._set_pos, overlay._show_no_activate,
                    overlay._clamp_conf, overlay._view):
            with self.subTest(obj=obj):
                self.assertTrue(typing.get_type_hints(obj))

    def test_config_schema_annotations_resolve(self):
        expected = {
            schema.from_dict: schema.AppConfig,
            schema.to_dict: dict[str, Any],
            schema.as_defaults: schema.AppConfig,
            schema.validate_config: schema.AppConfig,
            schema.load_typed: schema.AppConfig,
        }
        for func, ret in expected.items():
            with self.subTest(func=func.__name__):
                self.assertEqual(typing.get_type_hints(func)['return'], ret)
        self.assertEqual(typing.get_type_hints(schema.from_dict)['data'],
                         Mapping[str, Any] | None)
        self.assertEqual(typing.get_type_hints(schema.load_typed)['base_dir'],
                         str | None)
        app_hints = typing.get_type_hints(schema.AppConfig)
        self.assertEqual(set(app_hints), set(config.default_config()))


if __name__ == '__main__':
    unittest.main()
