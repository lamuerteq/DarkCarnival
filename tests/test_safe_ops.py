"""Tests for darkcarnival.safe_ops: additive wrappers and thread logging."""
import logging
import shutil
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from darkcarnival import capture, config, safe_ops, updater
from darkcarnival import main as main_mod
from darkcarnival.inputlock import _Pump


class _SafeOpsBase(unittest.TestCase):
    """Isolate logging and config dir so tests never touch real APPDATA."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='dc_safe_ops_test_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self._data_patch = patch('darkcarnival.config.data_dir',
                                 return_value=self.tmp)
        self._data_patch.start()
        self.addCleanup(self._data_patch.stop)
        self._pkg = logging.getLogger('darkcarnival')
        self._pkg_handlers = list(self._pkg.handlers)
        self._pkg_propagate = self._pkg.propagate
        self._pkg_level = self._pkg.level
        for handler in self._pkg_handlers:
            self._pkg.removeHandler(handler)
        self._pkg.propagate = False
        self.addCleanup(self._restore_pkg)
        self.addCleanup(setattr, capture, 'PREFERRED', capture.PREFERRED)

    def _restore_pkg(self):
        for handler in list(self._pkg.handlers):
            self._pkg.removeHandler(handler)
        for handler in self._pkg_handlers:
            self._pkg.addHandler(handler)
        self._pkg.propagate = self._pkg_propagate
        self._pkg.setLevel(self._pkg_level)


class SafeCallTests(_SafeOpsBase):
    def test_success_returns_exact_result_and_passes_args(self):
        marker = object()
        calls = []

        def fn(a, b=None, *, c=None):
            calls.append((a, b, c))
            return marker

        with self.assertNoLogs('darkcarnival.safe_ops', level='DEBUG'):
            result = safe_ops.safe_call(fn, 1, b=2, c=3)
        self.assertIs(result, marker)
        self.assertEqual(calls, [(1, 2, 3)])

    def test_exception_logs_and_returns_default(self):
        sentinel = object()

        def boom(x):
            raise ValueError(f'bad {x}')

        with self.assertLogs('darkcarnival.safe_ops', level='ERROR') as cm:
            result = safe_ops.safe_call(boom, 7, default=sentinel)
        self.assertIs(result, sentinel)
        joined = '\n'.join(cm.output)
        self.assertIn('safe_call boom failed', joined)
        self.assertEqual(len(cm.records), 1)
        self.assertIsNotNone(cm.records[0].exc_info)
        self.assertIs(cm.records[0].exc_info[0], ValueError)

    def test_default_none_when_not_given(self):
        def boom():
            raise OSError('nope')

        with self.assertLogs('darkcarnival.safe_ops', level='ERROR') as cm:
            self.assertIsNone(safe_ops.safe_call(boom))
        self.assertIn('safe_call boom failed', '\n'.join(cm.output))

    def test_custom_logger_target_receives_record(self):
        def boom():
            raise RuntimeError('x')

        custom = logging.getLogger('darkcarnival.test_safe_ops_custom')
        with self.assertLogs('darkcarnival.test_safe_ops_custom',
                             level='ERROR') as cm:
            result = safe_ops.safe_call(boom, default='fallback', log=custom)
        self.assertEqual(result, 'fallback')
        self.assertIn('safe_call boom failed', '\n'.join(cm.output))

    def test_custom_logger_name_string_target(self):
        def boom():
            raise RuntimeError('x')

        with self.assertLogs('darkcarnival.test_safe_ops_byname',
                             level='ERROR') as cm:
            result = safe_ops.safe_call(
                boom, default=3, log='darkcarnival.test_safe_ops_byname')
        self.assertEqual(result, 3)
        self.assertIn('safe_call boom failed', '\n'.join(cm.output))

    def test_broken_log_target_still_returns_default(self):
        class BrokenLog:
            def exception(self, *args, **kwargs):
                raise RuntimeError('log broke')

        def boom():
            raise ValueError('orig')

        self.assertEqual(safe_ops.safe_call(boom, default=5, log=BrokenLog()), 5)

    def test_base_exception_propagates(self):
        def interrupt():
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            safe_ops.safe_call(interrupt)


class CaptureWrapperTests(_SafeOpsBase):
    def test_safe_find_game_window_success_dynamic_patch(self):
        info = (7, 10, 20, 1440, 810)
        with patch('darkcarnival.capture.find_game_window',
                   return_value=info) as fg:
            with self.assertNoLogs('darkcarnival.safe_ops', level='DEBUG'):
                self.assertIs(safe_ops.safe_find_game_window('Dota 2'), info)
            fg.assert_called_once_with('Dota 2')
        with patch('darkcarnival.main.capture.find_game_window',
                   return_value=info) as fg:
            self.assertIs(safe_ops.safe_find_game_window(), info)
            fg.assert_called_once_with('Dota 2')

    def test_safe_find_game_window_exception_returns_none_and_logs(self):
        with patch('darkcarnival.capture.find_game_window',
                   side_effect=OSError('boom')):
            with self.assertLogs('darkcarnival.safe_ops', level='WARNING') as cm:
                self.assertIsNone(safe_ops.safe_find_game_window('Dota 2'))
        self.assertIn('safe_find_game_window failed', '\n'.join(cm.output))
        self.assertEqual(cm.records[0].levelno, logging.WARNING)
        self.assertIsNotNone(cm.records[0].exc_info)
        self.assertIs(cm.records[0].exc_info[0], OSError)

    def test_safe_game_presence_success_passthrough(self):
        for value in ('ready', 'minimized', 'running', 'none'):
            with patch('darkcarnival.capture.game_presence',
                       return_value=value) as gp:
                with self.assertNoLogs('darkcarnival.safe_ops', level='DEBUG'):
                    self.assertEqual(safe_ops.safe_game_presence('Dota 2'), value)
                gp.assert_called_once_with('Dota 2')
        with patch('darkcarnival.capture.game_presence',
                   side_effect=['minimized']) as gp:
            self.assertEqual(safe_ops.safe_game_presence(), 'minimized')
            gp.assert_called_once_with('Dota 2')

    def test_safe_game_presence_exception_returns_none_string(self):
        with patch('darkcarnival.capture.game_presence',
                   side_effect=RuntimeError('x')):
            with self.assertLogs('darkcarnival.safe_ops', level='WARNING') as cm:
                self.assertEqual(safe_ops.safe_game_presence('Dota 2'), 'none')
        self.assertIn('safe_game_presence failed', '\n'.join(cm.output))
        self.assertIsNotNone(cm.records[0].exc_info)

    def test_safe_window_active_success_bool(self):
        for value in (True, False):
            with patch('darkcarnival.capture.window_active',
                       return_value=value) as wa:
                with self.assertNoLogs('darkcarnival.safe_ops', level='DEBUG'):
                    self.assertIs(safe_ops.safe_window_active(0x100), value)
                wa.assert_called_once_with(0x100)

    def test_safe_window_active_exception_returns_false(self):
        with patch('darkcarnival.capture.window_active',
                   side_effect=OSError('boom')):
            with self.assertLogs('darkcarnival.safe_ops', level='WARNING') as cm:
                self.assertIs(safe_ops.safe_window_active(0x100), False)
        self.assertIn('safe_window_active failed', '\n'.join(cm.output))
        self.assertIsNotNone(cm.records[0].exc_info)


class ConfigWrapperTests(_SafeOpsBase):
    def test_safe_load_config_success_returns_exact_dict(self):
        loaded = {'fps': 75, 'marker': object()}
        with patch('darkcarnival.config.load', return_value=loaded) as ld:
            with self.assertNoLogs('darkcarnival.safe_ops', level='DEBUG'):
                result = safe_ops.safe_load_config('C:/base')
            self.assertIs(result, loaded)
            ld.assert_called_once_with('C:/base')
        with patch('darkcarnival.main.cfgmod.load', return_value=loaded) as ld:
            self.assertIs(safe_ops.safe_load_config(), loaded)
            ld.assert_called_once_with(None)

    def test_safe_load_config_exception_returns_default_config(self):
        with patch('darkcarnival.main.cfgmod.load',
                   side_effect=OSError('disk')):
            with self.assertLogs('darkcarnival.safe_ops', level='ERROR') as cm:
                result = safe_ops.safe_load_config('C:/base')
        self.assertEqual(result, config.default_config())
        joined = '\n'.join(cm.output)
        self.assertIn('safe_load_config failed', joined)
        self.assertIsNotNone(cm.records[0].exc_info)
        self.assertIs(cm.records[0].exc_info[0], OSError)

    def test_safe_load_config_uses_default_config_fallback(self):
        sentinel = {'fps': 11}
        with patch('darkcarnival.config.load', side_effect=OSError('disk')), \
                patch('darkcarnival.config.default_config',
                      return_value=sentinel) as dc:
            with self.assertLogs('darkcarnival.safe_ops', level='ERROR'):
                result = safe_ops.safe_load_config()
        self.assertIs(result, sentinel)
        dc.assert_called_once_with()

    def test_safe_load_config_default_config_failure_returns_empty(self):
        with patch('darkcarnival.config.load', side_effect=OSError('disk')), \
                patch('darkcarnival.config.default_config',
                      side_effect=RuntimeError('schema')):
            with self.assertLogs('darkcarnival.safe_ops', level='ERROR') as cm:
                result = safe_ops.safe_load_config()
        self.assertEqual(result, {})
        joined = '\n'.join(cm.output)
        self.assertIn('safe_load_config failed', joined)
        self.assertIn('default_config failed', joined)

    def test_safe_save_config_success_returns_true(self):
        cfg = config.default_config()
        with patch('darkcarnival.config.save', return_value=None) as sv:
            with self.assertNoLogs('darkcarnival.safe_ops', level='DEBUG'):
                self.assertIs(safe_ops.safe_save_config('C:/base', cfg), True)
            sv.assert_called_once_with('C:/base', cfg)

    def test_safe_save_config_exception_returns_false_without_raising(self):
        cfg = config.default_config()
        with patch('darkcarnival.main.cfgmod.save',
                   side_effect=OSError('denied')):
            with self.assertLogs('darkcarnival.safe_ops', level='ERROR') as cm:
                result = safe_ops.safe_save_config('C:/base', cfg)
        self.assertIs(result, False)
        joined = '\n'.join(cm.output)
        self.assertIn('safe_save_config failed', joined)
        self.assertIsNotNone(cm.records[0].exc_info)
        self.assertIs(cm.records[0].exc_info[0], OSError)


class MainWiringTests(_SafeOpsBase):
    def test_dota_window_find_exception_returns_none_pair(self):
        with patch('darkcarnival.capture.find_game_window',
                   side_effect=OSError('boom')):
            with self.assertLogs('darkcarnival.safe_ops', level='WARNING') as cm:
                self.assertEqual(
                    main_mod._dota_window({'window_title': 'Dota 2'}),
                    (None, None))
        self.assertIn('safe_find_game_window failed', '\n'.join(cm.output))

    def test_dota_window_success_unchanged(self):
        with patch('darkcarnival.capture.find_game_window',
                   return_value=(7, 10, 20, 1440, 810)):
            with self.assertNoLogs('darkcarnival.safe_ops', level='DEBUG'):
                self.assertEqual(
                    main_mod._dota_window({'window_title': 'Dota 2'}),
                    (7, (10, 20, 1440, 810)))

    def test_presence_only_wraps_game_presence_failure(self):
        with patch('darkcarnival.capture.game_presence',
                   side_effect=RuntimeError('boom')):
            with self.assertLogs('darkcarnival.safe_ops', level='WARNING') as cm:
                self.assertEqual(
                    main_mod._presence_only({'window_title': 'Dota 2'}), 'none')
        self.assertIn('safe_game_presence failed', '\n'.join(cm.output))
        with patch('darkcarnival.capture.game_presence',
                   return_value='minimized'):
            self.assertEqual(
                main_mod._presence_only({'window_title': 'X'}), 'minimized')

    def test_window_focus_falls_back_to_grid_on_exception(self):
        grid_win = object()
        with patch('darkcarnival.main.capture.window_active',
                   side_effect=OSError('boom')), \
                patch('darkcarnival.main._grid_focused',
                      return_value=True) as gf:
            with self.assertLogs('darkcarnival.safe_ops', level='WARNING') as cm:
                self.assertTrue(main_mod._window_focus(0x100, grid_win))
            gf.assert_called_once_with(grid_win)
        self.assertIn('safe_window_active failed', '\n'.join(cm.output))
        with patch('darkcarnival.main.capture.window_active',
                   return_value=True) as wa, \
                patch('darkcarnival.main._grid_focused') as gf:
            self.assertTrue(main_mod._window_focus(0x100, grid_win))
            wa.assert_called_once_with(0x100)
            gf.assert_not_called()
        with patch('darkcarnival.main.capture.window_active') as wa:
            self.assertFalse(main_mod._window_focus(None, grid_win))
            wa.assert_not_called()

    def test_menu_load_failure_uses_default_config(self):
        with self.assertLogs('darkcarnival.safe_ops', level='ERROR') as cm, \
                patch('darkcarnival.main.cfgmod.load',
                      side_effect=OSError('disk')), \
                patch('darkcarnival.main.banner') as banner, \
                patch('builtins.input', return_value='0'):
            main_mod.menu()
        banner.assert_called_once_with(config.default_config())
        self.assertIn('safe_load_config failed', '\n'.join(cm.output))

    def test_menu_save_failure_does_not_raise(self):
        cfg = config.default_config()
        with self.assertLogs('darkcarnival.safe_ops', level='ERROR') as cm, \
                patch('darkcarnival.main.cfgmod.load', return_value=cfg), \
                patch('darkcarnival.main.cfgmod.save',
                      side_effect=OSError('disk')), \
                patch('darkcarnival.main.banner') as banner, \
                patch('builtins.input', side_effect=['2', '0']):
            main_mod.menu()
        self.assertEqual(banner.call_count, 2)
        self.assertFalse(cfg['lock_mouse'])
        self.assertIn('safe_save_config failed', '\n'.join(cm.output))

    def test_menu_success_path_still_calls_cfgmod(self):
        cfg = config.default_config()
        cfg['display_mode'] = 'both'
        saved = []
        with patch('darkcarnival.main.cfgmod.load', return_value=cfg) as ld, \
                patch('darkcarnival.main.cfgmod.save',
                      side_effect=lambda base, c: saved.append(
                          (base, c['display_mode']))), \
                patch('darkcarnival.main.banner'), \
                patch('builtins.input', side_effect=['3', '0']):
            main_mod.menu()
        self.assertEqual(saved, [(main_mod.BASE_DIR, 'window')])
        self.assertEqual(ld.call_count, 1)

    def test_main_load_failure_uses_default_config_and_continues(self):
        default_cfg = config.default_config()
        with self.assertLogs('darkcarnival.safe_ops', level='ERROR') as cm, \
                patch('darkcarnival.main.setup_logging'), \
                patch('darkcarnival.ui.enable_dpi_awareness'), \
                patch('darkcarnival.main.cfgmod.load',
                      side_effect=OSError('disk')), \
                patch('darkcarnival.main._update_check_start') as ucs, \
                patch('darkcarnival.main.menu') as menu_mock:
            rc = main_mod.main([])
        self.assertEqual(rc, 0)
        menu_mock.assert_called_once_with()
        ucs.assert_called_once_with(default_cfg)
        self.assertEqual(capture.PREFERRED, default_cfg.get('capture', 'auto'))
        self.assertIn('safe_load_config failed', '\n'.join(cm.output))


class BackgroundThreadLoggingTests(_SafeOpsBase):
    def test_capture_make_runner_success_path(self):
        owner = SimpleNamespace(_tls=threading.local())
        stop_event = threading.Event()
        seen = {}

        def target():
            seen['generation'] = owner._tls.generation
            seen['stop'] = owner._tls.stop

        runner = capture.ScreenCapture._make_runner(owner, 9, stop_event, target)
        with self.assertNoLogs('darkcarnival.capture', level='DEBUG'):
            with patch('threading.excepthook') as hook:
                th = threading.Thread(target=runner, daemon=True)
                th.start()
                th.join(timeout=2.0)
                self.assertFalse(th.is_alive())
                hook.assert_not_called()
        self.assertEqual(seen['generation'], 9)
        self.assertIs(seen['stop'], stop_event)

    def test_capture_make_runner_logs_and_reraises(self):
        owner = SimpleNamespace(_tls=threading.local())
        stop_event = threading.Event()
        seen = {}

        def boom():
            seen['generation'] = owner._tls.generation
            seen['stop'] = owner._tls.stop
            raise RuntimeError('capture boom')

        runner = capture.ScreenCapture._make_runner(owner, 5, stop_event, boom)
        with self.assertLogs('darkcarnival.capture', level='ERROR') as cm:
            with patch('threading.excepthook') as hook:
                th = threading.Thread(target=runner, daemon=True)
                th.start()
                th.join(timeout=2.0)
                self.assertFalse(th.is_alive())
        joined = '\n'.join(cm.output)
        self.assertIn('capture thread failed', joined)
        self.assertIn('capture boom', joined)
        self.assertIsNotNone(cm.records[0].exc_info)
        self.assertIs(cm.records[0].exc_info[0], RuntimeError)
        hook.assert_called_once()
        args = hook.call_args[0][0]
        self.assertIsInstance(args.exc_value, RuntimeError)
        self.assertEqual(seen['generation'], 5)
        self.assertIs(seen['stop'], stop_event)

    def test_inputlock_pump_logs_thread_failure_and_keeps_error(self):
        class _BadPump(_Pump):
            def _setup(self):
                raise RuntimeError('pump boom')

            def _loop(self):
                pass

            def _wake(self):
                pass

            _wake_stop = _wake

            def _cleanup(self):
                pass

        pump = _BadPump()
        with self.assertLogs('darkcarnival.inputlock', level='ERROR') as cm:
            with self.assertRaises(RuntimeError) as ctx:
                pump.start(lambda: None, lambda: None)
        self.assertIn('pump boom', str(ctx.exception))
        self.assertIn('mouse pump thread failed', '\n'.join(cm.output))
        self.assertIsNotNone(cm.records[0].exc_info)

    def test_updater_thread_logs_unexpected_failure(self):
        with self.assertLogs('darkcarnival.updater', level='WARNING') as cm, \
                patch('darkcarnival.updater.check_latest',
                      side_effect=RuntimeError('update boom')):
            handle = updater.UpdateCheckHandle(current='1.0.0', timeout=0.01)
            self.assertTrue(handle.wait(2.0))
        self.assertIsNotNone(handle.info)
        self.assertIn('update boom', handle.info.error or '')
        joined = '\n'.join(cm.output)
        self.assertIn('update check thread failed', joined)
        self.assertIn('update boom', joined)


if __name__ == '__main__':
    unittest.main()
