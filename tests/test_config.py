"""Тесты пользовательского расположения config.json (вне папки программы)."""
import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

from darkcarnival import config


def _sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = self._td.name
        self.base = os.path.join(self.tmp, 'program')
        os.makedirs(self.base, exist_ok=True)
        self.user_dir = os.path.join(self.tmp, 'roaming', config.APP_NAME)
        self.user_config = os.path.join(self.user_dir, 'config.json')
        # Прежняя папка настроек (старое имя приложения) — изолируем от реального
        # %APPDATA% машины, где тесты запускаются.
        self.old_dir = os.path.join(self.tmp, 'roaming', config.OLD_APP_NAME)
        self.old_config = os.path.join(self.old_dir, 'config.json')
        self._old_dir_patch = mock.patch.object(
            config, 'old_data_dir', return_value=self.old_dir)
        self._old_dir_patch.start()
        self.addCleanup(self._old_dir_patch.stop)

    def _use_env_old_data_dir(self):
        """Вернуть настоящую old_data_dir (вычисляется из APPDATA/XDG)."""
        self._old_dir_patch.stop()
        self.addCleanup(self._old_dir_patch.start)

    def _write_json(self, path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _read_json(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    # ---- data_dir / config_path -------------------------------------

    def test_data_dir_windows_uses_appdata(self):
        appdata = os.path.join(self.tmp, 'Roaming')
        with mock.patch.object(os, 'name', 'nt'), \
                mock.patch.dict(os.environ, {'APPDATA': appdata}, clear=False):
            self.assertEqual(config.data_dir(),
                             os.path.join(appdata, 'DarkCarnival'))

    def test_data_dir_windows_fallback_without_appdata(self):
        fallback = os.path.join(self.tmp, 'FallbackRoaming')
        with mock.patch.object(os, 'name', 'nt'), \
                mock.patch.dict(os.environ, {'APPDATA': ''}, clear=False), \
                mock.patch('os.path.expanduser', return_value=fallback) as eu:
            self.assertEqual(config.data_dir(),
                             os.path.join(fallback, 'DarkCarnival'))
            eu.assert_called_once_with('~\\AppData\\Roaming')

    def test_data_dir_posix_uses_xdg(self):
        xdg = os.path.join(self.tmp, 'xdg')
        with mock.patch.object(os, 'name', 'posix'), \
                mock.patch.dict(os.environ, {'XDG_CONFIG_HOME': xdg},
                                clear=False):
            self.assertEqual(config.data_dir(),
                             os.path.join(xdg, 'DarkCarnival'))

    def test_data_dir_posix_default_home_config(self):
        home = os.path.join(self.tmp, 'home')
        env = {k: v for k, v in os.environ.items()
               if k != 'XDG_CONFIG_HOME'}
        with mock.patch.object(os, 'name', 'posix'), \
                mock.patch.dict(os.environ, env, clear=True), \
                mock.patch('os.path.expanduser', return_value=home):
            self.assertEqual(config.data_dir(),
                             os.path.join(home, '.config', 'DarkCarnival'))

    def test_config_path_in_per_user_dir_not_base_dir(self):
        appdata = os.path.join(self.tmp, 'Roaming')
        with mock.patch.object(os, 'name', 'nt'), \
                mock.patch.dict(os.environ, {'APPDATA': appdata}, clear=False):
            p = config.config_path(self.base)
            expected = os.path.join(appdata, 'DarkCarnival', 'config.json')
            self.assertEqual(p, expected)
            self.assertEqual(config.config_path(), expected)
            self.assertFalse(p.startswith(self.base + os.sep))
            self.assertNotEqual(os.path.dirname(p), self.base)

    def test_old_data_dir_matches_old_name_in_same_env(self):
        self._use_env_old_data_dir()
        appdata = os.path.join(self.tmp, 'Roaming')
        with mock.patch.object(os, 'name', 'nt'), \
                mock.patch.dict(os.environ, {'APPDATA': appdata}, clear=False):
            self.assertEqual(config.old_data_dir(),
                             os.path.join(appdata, 'DarkCarnaval'))
            self.assertEqual(config.data_dir(),
                             os.path.join(appdata, 'DarkCarnival'))
        xdg = os.path.join(self.tmp, 'xdg')
        with mock.patch.object(os, 'name', 'posix'), \
                mock.patch.dict(os.environ, {'XDG_CONFIG_HOME': xdg},
                                clear=False):
            self.assertEqual(config.old_data_dir(),
                             os.path.join(xdg, 'DarkCarnaval'))
            self.assertEqual(config.data_dir(),
                             os.path.join(xdg, 'DarkCarnival'))

    # ---- save / load -------------------------------------------------

    def test_save_load_roundtrip_via_appdata_env(self):
        appdata = os.path.join(self.tmp, 'Roaming')
        expected_dir = os.path.join(appdata, 'DarkCarnival')
        expected = os.path.join(expected_dir, 'config.json')
        with mock.patch.object(os, 'name', 'nt'), \
                mock.patch.dict(os.environ, {'APPDATA': appdata}, clear=False):
            cfg = config.default_config()
            cfg['display_mode'] = 'overlay'
            cfg['fps'] = 144
            cfg['window_title'] = 'Дота 2'
            cfg['grid_x'] = 123
            config.save(self.base, cfg)
            self.assertTrue(os.path.isdir(expected_dir))
            self.assertTrue(os.path.isfile(expected))
            self.assertFalse(
                os.path.exists(os.path.join(self.base, 'config.json')))
            self.assertFalse(os.path.exists(expected + '.tmp'))
            with open(expected, 'r', encoding='utf-8') as f:
                raw = f.read()
            self.assertIn('Дота 2', raw)  # ensure_ascii=False
            self.assertIn('\n  "version": 5', raw)  # indent=2
            self._read_json(expected)
            loaded = config.load(self.base)
            self.assertEqual(loaded['display_mode'], 'overlay')
            self.assertEqual(loaded['fps'], 144)
            self.assertEqual(loaded['window_title'], 'Дота 2')
            self.assertEqual(loaded['grid_x'], 123)
            self.assertFalse(
                os.path.exists(os.path.join(self.base, 'config.json')))

    def test_save_atomic_tmp_then_replace(self):
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.default_config()
            config.save(self.base, cfg)
            target = config.config_path()
            cfg2 = dict(cfg)
            cfg2['fps'] = 75
            with mock.patch('os.replace', wraps=os.replace) as rep:
                config.save(self.base, cfg2)
            rep.assert_called_once()
            src, dst = rep.call_args[0]
            self.assertEqual(src, target + '.tmp')
            self.assertEqual(dst, target)
            self.assertFalse(os.path.exists(target + '.tmp'))
            self.assertEqual(config.load(self.base)['fps'], 75)

    def test_save_failure_leaves_old_config_intact(self):
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.default_config()
            config.save(self.base, cfg)
            bad = dict(cfg)
            bad['fps'] = {1, 2}  # не сериализуется в JSON
            with self.assertRaises(TypeError):
                config.save(self.base, bad)
            self.assertEqual(self._read_json(self.user_config)['fps'], 60)
            self.assertEqual(config.load(self.base)['fps'], 60)

    def test_defaults_when_no_file(self):
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            self.assertEqual(config.load(self.base), config.default_config())
            self.assertEqual(config.load(), config.default_config())
            self.assertFalse(os.path.exists(self.user_config))

    def test_malformed_json_ignored(self):
        os.makedirs(self.user_dir, exist_ok=True)
        with open(self.user_config, 'w', encoding='utf-8') as f:
            f.write('{broken json')
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            self.assertEqual(config.load(self.base), config.default_config())

    def test_permission_error_ignored(self):
        self._write_json(self.user_config, {'fps': 144})
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir), \
                mock.patch('builtins.open',
                           side_effect=PermissionError('denied')):
            self.assertEqual(config.load(self.base), config.default_config())

    # ---- version migration -------------------------------------------

    def test_version_lt_3_migration(self):
        self._write_json(self.user_config, {
            'version': 2,
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'grid_x': 42,
            'unknown_key': True,
        })
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
        self.assertEqual(cfg['after_game'], 'wait')
        self.assertEqual(cfg['max_mouse_lock_s'], 30.0)
        self.assertEqual(cfg['fps'], 144)
        self.assertEqual(cfg['grid_x'], 42)
        self.assertNotIn('unknown_key', cfg)
        self.assertEqual(cfg['version'], 5)

    def test_migrate_old_both_once_and_preserve_explicit_choice(self):
        cfg = config.default_config()
        config._apply_loaded(cfg, {'version': 3, 'display_mode': 'both', 'opacity': 85})
        self.assertEqual((cfg['display_mode'], cfg['opacity']), ('overlay', 85))
        config._apply_loaded(cfg, {'version': 5, 'display_mode': 'both'})
        self.assertEqual(cfg['display_mode'], 'both')

    def test_missing_version_treated_as_old(self):
        self._write_json(self.user_config, {
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
        })
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
        self.assertEqual(cfg['after_game'], 'wait')
        self.assertEqual(cfg['max_mouse_lock_s'], 30.0)

    def test_version_3_values_preserved(self):
        self._write_json(self.user_config, {
            'version': 3,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'display_mode': 'window',
        })
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
        self.assertEqual(cfg['after_game'], 'exit')
        self.assertEqual(cfg['max_mouse_lock_s'], 25.0)
        self.assertEqual(cfg['display_mode'], 'window')

    def test_version_3_invalid_or_missing_after_game_falls_back_to_wait(self):
        # Битый after_game не должен молча останавливать живой режим после
        # первой же игры: неизвестное/пустое/null значение = 'wait'.
        for bad in ('bogus', '', None, 0, 1, [], {}, 'exit!'):
            with self.subTest(after_game=bad):
                self._write_json(self.user_config, {
                    'version': 3,
                    'fps': 90,
                    'after_game': bad,
                })
                with mock.patch.object(config, 'data_dir',
                                       return_value=self.user_dir):
                    cfg = config.load(self.base)
                self.assertEqual(cfg['after_game'], 'wait')
                self.assertEqual(cfg['fps'], 90)
        # отсутствующий ключ -> значение по умолчанию 'wait'
        self._write_json(self.user_config, {'version': 3, 'fps': 90})
        with mock.patch.object(config, 'data_dir', return_value=self.user_dir):
            self.assertEqual(config.load(self.base)['after_game'], 'wait')

    def test_version_3_after_game_valid_values_normalized_and_preserved(self):
        for raw, expected in (
                ('wait', 'wait'), (' exit ', 'exit'), ('MENU', 'menu'),
                ('Wait', 'wait'), ('menu', 'menu'), ('exit', 'exit')):
            with self.subTest(raw=raw):
                self._write_json(self.user_config, {
                    'version': 3, 'after_game': raw,
                })
                with mock.patch.object(config, 'data_dir',
                                       return_value=self.user_dir):
                    cfg = config.load(self.base)
                self.assertEqual(cfg['after_game'], expected)

    def test_after_game_mode_helper(self):
        self.assertEqual(config.default_config()['after_game'], 'wait')
        self.assertEqual(config._after_game_mode(None), 'wait')
        self.assertEqual(config._after_game_mode({}), 'wait')
        self.assertEqual(config._after_game_mode({'after_game': 'bogus'}), 'wait')
        self.assertEqual(config._after_game_mode({'after_game': None}), 'wait')
        self.assertEqual(config._after_game_mode({'after_game': 123}), 'wait')
        self.assertEqual(config._after_game_mode({'after_game': ' WAIT '}), 'wait')
        self.assertEqual(config._after_game_mode({'after_game': 'Exit'}), 'exit')
        self.assertEqual(config._after_game_mode({'after_game': 'menu'}), 'menu')
        self.assertEqual(config._after_game_mode(object()), 'wait')
        # default_config() всегда даёт валидный режим
        self.assertEqual(config._after_game_mode(config.default_config()), 'wait')

    def test_check_updates_default_and_disabled_in_config(self):
        self.assertIs(config.default_config()['check_updates'], True)
        self._write_json(self.user_config, {'version': 3, 'check_updates': False})
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
        self.assertIs(cfg['check_updates'], False)
        # старый конфиг без поля получает значение по умолчанию True
        self._write_json(self.user_config, {'version': 3, 'fps': 120})
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg2 = config.load(self.base)
        self.assertEqual(cfg2['fps'], 120)
        self.assertIs(cfg2['check_updates'], True)

    # ---- migration from old user folder (DarkCarnaval -> DarkCarnival) ----

    def test_old_user_config_migrated_to_new_user_dir(self):
        self._write_json(self.old_config, {
            'version': 2,
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'grid_x': 321,
            'display_mode': 'overlay',
            'unknown_key': True,
        })
        with open(self.old_config, 'rb') as f:
            old_before = f.read()
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
            self.assertEqual(cfg['fps'], 144)
            self.assertEqual(cfg['after_game'], 'wait')
            self.assertEqual(cfg['max_mouse_lock_s'], 30.0)
            self.assertEqual(cfg['grid_x'], 321)
            self.assertEqual(cfg['display_mode'], 'overlay')
            self.assertNotIn('unknown_key', cfg)
            # новый файл создан в DarkCarnival, старый не тронут
            self.assertTrue(os.path.isfile(self.user_config))
            migrated = self._read_json(self.user_config)
            self.assertEqual(migrated['version'], 5)
            self.assertEqual(migrated['fps'], 144)
            self.assertEqual(migrated['after_game'], 'wait')
            with open(self.old_config, 'rb') as f:
                self.assertEqual(f.read(), old_before)
            # последующий load читает новый файл, старый не используется
            new_cfg = config.default_config()
            new_cfg['fps'] = 90
            config.save(self.base, new_cfg)
            self.assertEqual(config.load(self.base)['fps'], 90)
            with open(self.old_config, 'rb') as f:
                self.assertEqual(f.read(), old_before)

    def test_old_user_config_migrated_via_appdata_env(self):
        self._use_env_old_data_dir()
        appdata = os.path.join(self.tmp, 'Roaming')
        old_path = os.path.join(appdata, 'DarkCarnaval', 'config.json')
        new_path = os.path.join(appdata, 'DarkCarnival', 'config.json')
        self._write_json(old_path, {
            'version': 3,
            'fps': 120,
            'grid_x': 77,
            'display_mode': 'window',
        })
        with open(old_path, 'rb') as f:
            old_before = f.read()
        with mock.patch.object(os, 'name', 'nt'), \
                mock.patch.dict(os.environ, {'APPDATA': appdata},
                                clear=False):
            cfg = config.load()
            self.assertEqual(cfg['fps'], 120)
            self.assertEqual(cfg['grid_x'], 77)
            self.assertEqual(cfg['display_mode'], 'window')
            self.assertTrue(os.path.isfile(new_path))
            self.assertEqual(self._read_json(new_path)['fps'], 120)
            self.assertFalse(
                os.path.exists(os.path.join(self.base, 'config.json')))
            with open(old_path, 'rb') as f:
                self.assertEqual(f.read(), old_before)
            self.assertEqual(config.load()['fps'], 120)

    def test_old_user_config_wins_over_legacy_and_new_wins_over_old(self):
        self._write_json(self.old_config, {'version': 3, 'fps': 333})
        self._write_json(os.path.join(self.base, 'config.json'),
                         {'version': 3, 'fps': 444})
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
            self.assertEqual(cfg['fps'], 333)
            self.assertEqual(self._read_json(self.user_config)['fps'], 333)
            # существующий новый конфиг важнее старого пользовательского
            self._write_json(self.user_config, {'version': 3, 'fps': 111})
            self.assertEqual(config.load(self.base)['fps'], 111)
            self.assertEqual(self._read_json(self.old_config)['fps'], 333)

    def test_malformed_old_user_config_ignored(self):
        os.makedirs(self.old_dir, exist_ok=True)
        with open(self.old_config, 'w', encoding='utf-8') as f:
            f.write('{broken')
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            self.assertEqual(config.load(self.base), config.default_config())
            self.assertFalse(os.path.exists(self.user_config))

    def test_old_user_migration_write_failure_returns_loaded(self):
        self._write_json(self.old_config, {
            'version': 3,
            'fps': 144,
            'display_mode': 'overlay',
        })
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir), \
                mock.patch.object(config, 'save',
                                  side_effect=OSError('disk full')):
            cfg = config.load(self.base)
        self.assertEqual(cfg['fps'], 144)
        self.assertEqual(cfg['display_mode'], 'overlay')
        self.assertFalse(os.path.exists(self.user_config))
        self.assertTrue(os.path.exists(self.old_config))

    # ---- legacy migration --------------------------------------------

    def test_legacy_file_migrated_to_user_dir(self):
        legacy_path = os.path.join(self.base, 'config.json')
        self._write_json(legacy_path, {
            'version': 2,
            'fps': 144,
            'after_game': 'exit',
            'max_mouse_lock_s': 25.0,
            'grid_x': 1495,
            'grid_y': 715,
            'display_mode': 'overlay',
            'unknown_key': 'x',
        })
        with open(legacy_path, 'rb') as f:
            legacy_before = f.read()
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
            self.assertEqual(cfg['fps'], 144)
            self.assertEqual(cfg['after_game'], 'wait')
            self.assertEqual(cfg['max_mouse_lock_s'], 30.0)
            self.assertEqual(cfg['grid_x'], 1495)
            self.assertEqual(cfg['grid_y'], 715)
            self.assertEqual(cfg['display_mode'], 'overlay')
            self.assertNotIn('unknown_key', cfg)
            self.assertTrue(os.path.isfile(self.user_config))
            migrated = self._read_json(self.user_config)
            self.assertEqual(migrated['version'], 5)
            self.assertEqual(migrated['fps'], 144)
            self.assertEqual(migrated['after_game'], 'wait')
            # старый файл не тронут и не удалён
            with open(legacy_path, 'rb') as f:
                self.assertEqual(f.read(), legacy_before)
            # последующий load читает новый файл, а не старый
            new_cfg = config.default_config()
            new_cfg['fps'] = 90
            new_cfg['display_mode'] = 'window'
            config.save(self.base, new_cfg)
            loaded2 = config.load(self.base)
            self.assertEqual(loaded2['fps'], 90)
            self.assertEqual(loaded2['display_mode'], 'window')
            with open(legacy_path, 'rb') as f:
                self.assertEqual(f.read(), legacy_before)

    def test_existing_new_config_wins_over_legacy(self):
        self._write_json(self.user_config, {'version': 3, 'fps': 111})
        self._write_json(os.path.join(self.base, 'config.json'),
                         {'version': 3, 'fps': 222})
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
        self.assertEqual(cfg['fps'], 111)

    def test_legacy_migration_write_failure_returns_loaded(self):
        legacy_path = os.path.join(self.base, 'config.json')
        self._write_json(legacy_path, {
            'version': 3,
            'fps': 144,
            'display_mode': 'overlay',
        })
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir), \
                mock.patch.object(config, 'save',
                                  side_effect=OSError('disk full')):
            cfg = config.load(self.base)
        self.assertEqual(cfg['fps'], 144)
        self.assertEqual(cfg['display_mode'], 'overlay')
        self.assertFalse(os.path.exists(self.user_config))
        self.assertTrue(os.path.exists(legacy_path))

    def test_malformed_legacy_ignored(self):
        legacy_path = os.path.join(self.base, 'config.json')
        with open(legacy_path, 'w', encoding='utf-8') as f:
            f.write('{broken')
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            self.assertEqual(config.load(self.base), config.default_config())
            self.assertFalse(os.path.exists(self.user_config))

    def test_load_without_base_dir_does_not_migrate(self):
        self._write_json(os.path.join(self.base, 'config.json'),
                         {'version': 3, 'fps': 144})
        cwd = os.getcwd()
        try:
            os.chdir(self.base)
            with mock.patch.object(config, 'data_dir',
                                   return_value=self.user_dir):
                self.assertEqual(config.load(), config.default_config())
        finally:
            os.chdir(cwd)

    # ---- repo config protection --------------------------------------

    def test_repo_config_not_touched(self):
        # В публичном репозитории config.json не хранится; проверяем, что
        # старый файл рядом с программой не изменяется при load/save.
        legacy = os.path.join(self.base, 'config.json')
        self._write_json(legacy, {'version': 3, 'fps': 77})
        before_hash = _sha256(legacy)
        before_stat = os.stat(legacy)
        with mock.patch.object(config, 'data_dir',
                               return_value=self.user_dir):
            cfg = config.load(self.base)
            cfg['fps'] = 99
            config.save(self.base, cfg)
            config.load(self.base)
        self.assertEqual(_sha256(legacy), before_hash)
        self.assertEqual(os.stat(legacy).st_mtime_ns,
                         before_stat.st_mtime_ns)
        self.assertTrue(os.path.isfile(self.user_config))


if __name__ == '__main__':
    unittest.main()
