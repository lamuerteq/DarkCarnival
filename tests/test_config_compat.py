"""Обратная совместимость config.json: старые версии, пропуски, мусор, миграции.

Независимая проверка связки config.load / config.save и аддитивной схемы
config_schema (load_typed / from_dict / to_dict): старые конфиги v1/v2
(включая after_game='exit' и max_mouse_lock_s=25) мигрируют, новые ключи
получают умолчания, неизвестные ключи отбрасываются, битый JSON не роняет
загрузку, а типизированный загрузчик переживает любой мусор.
"""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from darkcarnival import config, config_schema as schema, constants, vision


class ConfigCompatTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='dc_cfg_compat_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.base = os.path.join(self.tmp, 'program')
        self.user_dir = os.path.join(self.tmp, 'roaming', 'DarkCarnival')
        self.old_dir = os.path.join(self.tmp, 'roaming', 'DarkCarnaval')
        os.makedirs(self.base, exist_ok=True)
        for target, value in (('data_dir', self.user_dir),
                              ('old_data_dir', self.old_dir)):
            p = mock.patch.object(config, target, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.user_config = os.path.join(self.user_dir, config.CONFIG_NAME)
        self.old_config = os.path.join(self.old_dir, config.CONFIG_NAME)

    # ---- helpers ------------------------------------------------------

    def _write_text(self, path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)

    def _write_json(self, path, data):
        self._write_text(path, json.dumps(data, ensure_ascii=False))

    def _read_json(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _assert_defaults_typed(self):
        self.assertEqual(schema.load_typed(self.base), schema.as_defaults())

    # ---- отсутствующий файл и битый JSON ------------------------------

    def test_missing_config_file_returns_defaults(self):
        self.assertFalse(os.path.exists(self.user_config))
        loaded = config.load(self.base)
        self.assertEqual(loaded, config.default_config())
        self.assertEqual(loaded['version'], 3)
        self.assertEqual(schema.load_typed(self.base), schema.as_defaults())
        # Загрузка ничего не создаёт сама по себе.
        self.assertFalse(os.path.exists(self.user_config))

    def test_broken_or_non_dict_json_falls_back_to_defaults(self):
        cases = (
            ('{broken json', 'truncated object'),
            ('', 'empty file'),
            ('   \n\t', 'whitespace only'),
            ('[1, 2, 3]', 'json list'),
            ('"just a string"', 'json string'),
            ('42', 'json number'),
            ('null', 'json null'),
            ('true', 'json bool'),
        )
        for raw, label in cases:
            with self.subTest(case=label):
                self._write_text(self.user_config, raw)
                self.assertEqual(config.load(self.base), config.default_config())
                self._assert_defaults_typed()

    # ---- старые версии: v1 / v2 / без version -------------------------

    def test_old_v2_config_migrates_like_v1(self):
        old_v2 = {
            'version': 2,
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'grid_x': 42,
            'unknown_key': True,
        }
        raw_v1 = {
            'version': 1,
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25,
            'grid_x': 42,
            'unknown_key': ['x'],
        }
        no_version = {
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'grid_x': 42,
        }
        for name, raw in (('v2', old_v2), ('v1', raw_v1), ('no-version', no_version)):
            with self.subTest(format=name):
                self._write_json(self.user_config, raw)
                cfg = config.load(self.base)
                self.assertEqual(cfg['version'], 3)
                self.assertEqual(cfg['after_game'], 'wait')
                self.assertEqual(cfg['max_mouse_lock_s'], 30.0)
                self.assertEqual(cfg['fps'], 144)
                self.assertEqual(cfg['grid_x'], 42)
                self.assertNotIn('unknown_key', cfg)
                self.assertEqual(set(cfg), set(config.default_config()))

                typed = schema.load_typed(self.base)
                self.assertEqual(typed.version, 3)
                self.assertEqual(typed.after_game, 'wait')
                self.assertEqual(typed.max_mouse_lock_s, 30.0)
                self.assertEqual(typed.fps, 144)
                self.assertEqual(typed.grid_x, 42)
                self.assertEqual(schema.to_dict(typed), cfg)
                self.assertEqual(schema.from_dict(raw), typed)
                self.assertEqual(schema.validate_config(raw), typed)

    def test_null_and_zero_version_treated_as_old(self):
        for version in (None, 0):
            with self.subTest(version=version):
                self._write_json(self.user_config, {
                    'version': version,
                    'after_game': 'EXIT ',
                    'max_mouse_lock_s': 25.0,
                    'fps': 100,
                })
                cfg = config.load(self.base)
                self.assertEqual(cfg['version'], 3)
                self.assertEqual(cfg['after_game'], 'wait')
                self.assertEqual(cfg['max_mouse_lock_s'], 30.0)
                self.assertEqual(cfg['fps'], 100)
                typed = schema.load_typed(self.base)
                self.assertEqual(typed.after_game, 'wait')
                self.assertEqual(typed.max_mouse_lock_s, 30.0)
                self.assertEqual(typed.fps, 100)

    def test_old_config_missing_new_keys_gets_new_defaults(self):
        self._write_json(self.user_config, {
            'version': 2,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
        })
        expected_new = {
            'display_mode': constants.DEFAULT_DISPLAY_MODE,
            'check_updates': True,
            'loot_counts': {'big': 12, 'heart': 1},
            'background': True,
            'close_after_unlock_s': 60.0,
            'capture': 'auto',
            'window_title': 'Dota 2',
            'client_w': vision.REF_W,
            'client_h': vision.REF_H,
            'corners': [list(p) for p in vision.REF_CORNERS],
            'lock_mouse': True,
            'bursts_per_game': 7,
            'grid_x': None,
            'grid_y': None,
        }
        cfg = config.load(self.base)
        for key, value in expected_new.items():
            with self.subTest(key=key):
                self.assertIn(key, cfg)
                self.assertEqual(cfg[key], value)
        self.assertEqual(cfg['display_mode'], 'both')
        self.assertIs(cfg['check_updates'], True)
        typed = schema.load_typed(self.base)
        for key, value in expected_new.items():
            with self.subTest(typed_key=key):
                self.assertEqual(getattr(typed, key), value)
        self.assertEqual(schema.to_dict(typed), cfg)

    def test_version3_old_style_values_are_not_migrated(self):
        # В v3 значения уже новые: exit и 25 с сохраняются как есть.
        self._write_json(self.user_config, {
            'version': 3,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'display_mode': 'overlay',
            'check_updates': False,
            'lock_mouse': False,
            'capture': 'mss',
            'fps': 90,
            'loot_counts': {'big': 5, 'heart': 2},
            'grid_x': 10,
            'grid_y': -20,
        })
        cfg = config.load(self.base)
        self.assertEqual(cfg['after_game'], 'exit')
        self.assertEqual(cfg['max_mouse_lock_s'], 25.0)
        self.assertEqual(cfg['display_mode'], 'overlay')
        self.assertIs(cfg['check_updates'], False)
        self.assertIs(cfg['lock_mouse'], False)
        self.assertEqual(cfg['capture'], 'mss')
        self.assertEqual(cfg['fps'], 90)
        self.assertEqual(cfg['loot_counts'], {'big': 5, 'heart': 2})
        self.assertEqual((cfg['grid_x'], cfg['grid_y']), (10, -20))
        typed = schema.load_typed(self.base)
        self.assertEqual(schema.to_dict(typed), cfg)

    def test_v2_menu_mode_after_game_is_preserved(self):
        # Миграция v2 касается только 'exit' -> 'wait' и 25 -> 30;
        # явный 'menu' и другие пределы блокировки остаются.
        self._write_json(self.user_config, {
            'version': 2,
            'after_game': 'menu',
            'max_mouse_lock_s': 10.5,
        })
        for loaded in (config.load(self.base), schema.to_dict(schema.load_typed(self.base))):
            self.assertEqual(loaded['after_game'], 'menu')
            self.assertEqual(loaded['max_mouse_lock_s'], 10.5)
            self.assertEqual(loaded['version'], 3)

    # ---- неизвестные ключи и мусорные типы ----------------------------

    def test_unknown_keys_never_leak_into_loaded_config(self):
        raw = {
            'version': 3,
            'fps': 75,
            'unknown_top': 1,
            'another_unknown': {'nested': [1, 2, 3]},
            'loot_counts': {'big': 8, 'heart': 2, 'mystery': 99},
        }
        self._write_json(self.user_config, raw)
        cfg = config.load(self.base)
        self.assertNotIn('unknown_top', cfg)
        self.assertNotIn('another_unknown', cfg)
        self.assertEqual(cfg['fps'], 75)
        self.assertEqual(set(cfg), set(config.default_config()))
        typed = schema.load_typed(self.base)
        self.assertEqual(typed.fps, 75)
        # Вложенный неизвестный ключ типизированная схема отбрасывает
        # (config.load передаёт loot_counts как есть — существующее поведение).
        self.assertEqual(typed.loot_counts, {'big': 8, 'heart': 2})
        self.assertNotIn('unknown_top', schema.to_dict(typed))
        self.assertEqual(cfg['loot_counts'], {'big': 8, 'heart': 2, 'mystery': 99})

    def test_garbage_field_types_do_not_crash_runtime_or_typed_loaders(self):
        garbage = {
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
            'after_game': ['exit'],
            'close_after_unlock_s': '60',
            'background': 0,
            'display_mode': 42,
            'loot_counts': 'oops',
            'grid_x': 'x',
            'grid_y': 'y',
            'check_updates': 'no',
            'unknown_key': {'nested': True},
        }
        self._write_json(self.user_config, garbage)
        # Рантайм-загрузчик не падает на мусорных значениях (v3) и отдаёт
        # полный набор ключей; after_game нормализуется в 'wait'.
        cfg = config.load(self.base)
        self.assertEqual(set(cfg), set(config.default_config()))
        self.assertEqual(cfg['version'], 3)
        self.assertEqual(cfg['after_game'], 'wait')
        self.assertNotIn('unknown_key', cfg)
        # Помощники рантайма нормализуют битые режимы в безопасные умолчания.
        self.assertEqual(config._after_game_mode(cfg), 'wait')
        self.assertEqual(config._display_mode(cfg), 'both')
        # Типизированный слой заменяет все неверные типы умолчаниями.
        self._assert_defaults_typed()
        self.assertEqual(schema.from_dict(garbage), schema.as_defaults())
        self.assertEqual(schema.to_dict(schema.load_typed(self.base)), config.default_config())

    def test_from_dict_accepts_non_mapping_garbage(self):
        for raw in (None, {}, [], [1, 2], 'garbage', 42, True, 3.5):
            with self.subTest(raw=raw):
                self.assertEqual(schema.from_dict(raw), schema.as_defaults())

    def test_non_numeric_version_typed_loader_is_safe(self):
        # Известное (существующее до агентов 1–5) поведение config.load:
        # нечисловая version роняет рантайм-загрузчик ValueError — это
        # зафиксировано в test_config_schema. Типизированный слой при этом
        # не падает: load_typed отдаёт умолчания, from_dict трактует мусор
        # в version как старую версию и применяет миграции.
        self._write_json(self.user_config, {'version': 'abc', 'fps': 144})
        with self.assertRaises(ValueError):
            config.load(self.base)
        self._assert_defaults_typed()

        typed = schema.from_dict({
            'version': 'abc', 'fps': 144, 'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
        })
        self.assertEqual(typed.version, 3)
        self.assertEqual(typed.fps, 144)
        self.assertEqual(typed.after_game, 'wait')
        self.assertEqual(typed.max_mouse_lock_s, 30.0)

        # Мусор в version других видов from_dict тоже переживает.
        for bad in (None, [], [1], {}, True, 3.5, '3x'):
            with self.subTest(version=bad):
                cfg = schema.from_dict({'version': bad, 'fps': 88,
                                        'after_game': 'exit'})
                self.assertEqual(cfg.version, 3)
                self.assertEqual(cfg.fps, 88)
        # Числовая строка '3' — уже новая версия: миграции нет.
        cfg3 = schema.from_dict({'version': '3', 'after_game': 'exit',
                                 'max_mouse_lock_s': 25.0})
        self.assertEqual(cfg3.after_game, 'exit')
        self.assertEqual(cfg3.max_mouse_lock_s, 25.0)

    # ---- миграция старых пользовательских папок -----------------------

    def test_old_user_dir_v2_config_migrated_and_saved(self):
        old_raw = {
            'version': 2,
            'fps': 120,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'unknown_key': True,
        }
        self._write_json(self.old_config, old_raw)
        with open(self.old_config, 'rb') as f:
            old_bytes = f.read()

        cfg = config.load(self.base)
        self.assertEqual(cfg['version'], 3)
        self.assertEqual(cfg['fps'], 120)
        self.assertEqual(cfg['after_game'], 'wait')
        self.assertEqual(cfg['max_mouse_lock_s'], 30.0)
        self.assertEqual(cfg['display_mode'], 'both')
        self.assertIs(cfg['check_updates'], True)
        self.assertNotIn('unknown_key', cfg)
        # Старый файл не тронут, новый создан с мигрированными значениями.
        with open(self.old_config, 'rb') as f:
            self.assertEqual(f.read(), old_bytes)
        self.assertTrue(os.path.isfile(self.user_config))
        saved = self._read_json(self.user_config)
        self.assertEqual(saved['version'], 3)
        self.assertEqual(saved['fps'], 120)
        self.assertEqual(saved['after_game'], 'wait')
        self.assertEqual(saved['max_mouse_lock_s'], 30.0)
        self.assertNotIn('unknown_key', saved)
        # Типизированный загрузчик читает уже новый файл и даёт то же самое.
        typed = schema.load_typed(self.base)
        self.assertEqual(schema.to_dict(typed), config.load(self.base))
        self.assertEqual(typed.fps, 120)

    def test_legacy_base_dir_v1_config_migrated_and_saved(self):
        legacy = os.path.join(self.base, config.CONFIG_NAME)
        self._write_json(legacy, {
            'version': 1,
            'fps': 77,
            'after_game': 'exit',
            'max_mouse_lock_s': 25,
        })
        cfg = config.load(self.base)
        self.assertEqual(cfg['fps'], 77)
        self.assertEqual(cfg['after_game'], 'wait')
        self.assertEqual(cfg['max_mouse_lock_s'], 30.0)
        self.assertEqual(cfg['display_mode'], 'both')
        self.assertTrue(os.path.isfile(self.user_config))
        saved = self._read_json(self.user_config)
        self.assertEqual(saved['version'], 3)
        self.assertEqual(saved['fps'], 77)
        typed = schema.load_typed(self.base)
        self.assertEqual(schema.to_dict(typed), cfg)

    def test_new_config_wins_over_old_and_legacy(self):
        self._write_json(self.old_config, {
            'version': 2, 'fps': 333, 'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
        })
        self._write_json(os.path.join(self.base, config.CONFIG_NAME), {
            'version': 2, 'fps': 444, 'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
        })
        self._write_json(self.user_config, {'version': 3, 'fps': 111})
        cfg = config.load(self.base)
        self.assertEqual(cfg['fps'], 111)
        self.assertEqual(cfg['after_game'], 'wait')
        self.assertEqual(schema.load_typed(self.base).fps, 111)


if __name__ == '__main__':
    unittest.main()
