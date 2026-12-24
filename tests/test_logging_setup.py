"""Tests for darkcarnival.logging_setup: file log, rotation, idempotency, fallback."""
import io
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from darkcarnival import config, logging_setup


class _BrokenStream:
    """Поток, который падает при записи (имитация сбоя файла после setup)."""

    def write(self, _data):
        raise OSError('disk write failed')

    def flush(self):
        raise OSError('disk write failed')

    def close(self):
        pass


class LoggingSetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='dc_log_test_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self._env_backup = {
            k: os.environ.get(k)
            for k in (logging_setup.ENV_LEVEL, logging_setup.ENV_DEBUG)
        }
        for key in self._env_backup:
            os.environ.pop(key, None)
        self._data_patch = patch('darkcarnival.config.data_dir', return_value=self.tmp)
        self._data_patch.start()
        self.addCleanup(self._data_patch.stop)
        self.addCleanup(self._restore_env)
        self.addCleanup(self._reset_logging)

    def _restore_env(self):
        for key, value in self._env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    @staticmethod
    def _reset_logging():
        root = logging.getLogger()
        pkg = logging.getLogger('darkcarnival')
        for lg in (root, pkg):
            for h in list(lg.handlers):
                if getattr(h, '_darkcarnival_handler', False):
                    lg.removeHandler(h)
                    try:
                        h.close()
                    except Exception:
                        pass
        pkg.setLevel(logging.NOTSET)
        pkg.propagate = True

    def _log_file(self):
        return os.path.join(self.tmp, 'logs', 'darkcarnival.log')

    def test_setup_creates_file_and_writes_formatted_line(self):
        result = logging_setup.setup_logging()
        self.assertIs(result, logging.getLogger('darkcarnival'))
        path = self._log_file()
        self.assertTrue(os.path.isfile(path), 'setup must create the log file')

        logging_setup.get_logger('darkcarnival.test_fmt').info('привет мир')
        logging.getLogger('darkcarnival.test_fmt').debug('скрыто при INFO')

        for h in logging.getLogger('darkcarnival').handlers:
            h.flush()
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1, text)
        pattern = (r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| INFO \| '
                   r'darkcarnival\.test_fmt \| привет мир$')
        self.assertRegex(lines[0], pattern)

    def test_rotating_handler_configured(self):
        logging_setup.setup_logging()
        handlers = [h for h in logging.getLogger('darkcarnival').handlers
                    if getattr(h, '_darkcarnival_handler', False)]
        self.assertEqual(len(handlers), 1)
        handler = handlers[0]
        self.assertIsInstance(handler, logging.handlers.RotatingFileHandler)
        self.assertEqual(handler.maxBytes, 2_000_000)
        self.assertEqual(handler.backupCount, 3)
        self.assertEqual(handler.encoding, 'utf-8')
        self.assertEqual(os.path.normcase(os.path.abspath(handler.baseFilename)),
                         os.path.normcase(os.path.abspath(self._log_file())))
        self.assertEqual(handler.level, logging.INFO)
        self.assertEqual(handler.formatter._fmt,
                         '%(asctime)s | %(levelname)s | %(name)s | %(message)s')
        self.assertEqual(handler.formatter.datefmt, '%Y-%m-%d %H:%M:%S')

    def test_idempotent_setup_does_not_duplicate_handlers(self):
        pkg = logging.getLogger('darkcarnival')
        logging_setup.setup_logging()
        first = list(pkg.handlers)
        logging_setup.setup_logging()
        logging_setup.setup_logging(level='INFO')
        self.assertEqual(len(pkg.handlers), 1)
        self.assertEqual(list(pkg.handlers), first)
        self.assertEqual(
            [h for h in logging.getLogger().handlers
             if getattr(h, '_darkcarnival_handler', False)], [])

        logging_setup.get_logger('darkcarnival.once').info('одна строка')
        for h in pkg.handlers:
            h.flush()
        with open(self._log_file(), 'r', encoding='utf-8') as f:
            text = f.read()
        self.assertEqual(text.count('одна строка'), 1, text)

    def test_repeated_setup_updates_level_without_duplicating(self):
        pkg = logging.getLogger('darkcarnival')
        logging_setup.setup_logging()
        handler = pkg.handlers[0]
        logging_setup.setup_logging(level='DEBUG')
        self.assertEqual(len(pkg.handlers), 1)
        self.assertIs(pkg.handlers[0], handler)
        self.assertEqual(pkg.level, logging.DEBUG)
        self.assertEqual(handler.level, logging.DEBUG)

    def test_force_setup_recreates_handler(self):
        pkg = logging.getLogger('darkcarnival')
        logging_setup.setup_logging()
        old = pkg.handlers[0]
        logging_setup.setup_logging(force=True)
        self.assertEqual(len(pkg.handlers), 1)
        self.assertIsNot(pkg.handlers[0], old)
        logging_setup.get_logger('darkcarnival.forced').info('после force')
        pkg.handlers[0].flush()
        with open(self._log_file(), 'r', encoding='utf-8') as f:
            self.assertIn('после force', f.read())

    def test_stale_root_handler_is_removed(self):
        root = logging.getLogger()
        stale = logging.StreamHandler(io.StringIO())
        stale._darkcarnival_handler = True
        root.addHandler(stale)
        logging_setup.setup_logging()
        self.assertNotIn(stale, root.handlers)
        self.assertEqual(len(logging.getLogger('darkcarnival').handlers), 1)

    def test_fallback_when_makedirs_fails_uses_stderr(self):
        err = io.StringIO()
        with patch('darkcarnival.logging_setup.os.makedirs',
                   side_effect=PermissionError('denied')):
            with redirect_stderr(err):
                logger = logging_setup.setup_logging()
                logger.info('fallback makedirs line')
        pkg = logging.getLogger('darkcarnival')
        self.assertEqual(len(pkg.handlers), 1)
        handler = pkg.handlers[0]
        self.assertTrue(getattr(handler, '_darkcarnival_stderr', False))
        self.assertNotIsInstance(handler, logging.FileHandler)
        self.assertIsInstance(handler, logging.StreamHandler)
        out = err.getvalue()
        self.assertIn('fallback makedirs line', out)
        self.assertRegex(out, r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| INFO \| darkcarnival \|')
        self.assertFalse(os.path.exists(self._log_file()))

    def test_fallback_when_rotating_handler_construction_fails(self):
        err = io.StringIO()
        with patch('darkcarnival.logging_setup.RotatingFileHandler',
                   side_effect=PermissionError('locked')):
            with redirect_stderr(err):
                logger = logging_setup.setup_logging()
                logger.warning('fallback ctor line')
        handler = logging.getLogger('darkcarnival').handlers[0]
        self.assertTrue(getattr(handler, '_darkcarnival_stderr', False))
        self.assertIn('fallback ctor line', err.getvalue())
        self.assertIn('| WARNING |', err.getvalue())

    def test_emit_failure_falls_back_to_stderr_without_raising(self):
        logging_setup.setup_logging()
        pkg = logging.getLogger('darkcarnival')
        handler = pkg.handlers[0]
        orig_stream = handler.stream
        handler.stream = _BrokenStream()
        err = io.StringIO()
        try:
            with redirect_stderr(err):
                logging.getLogger('darkcarnival.broken').error('после сбоя записи')
        finally:
            try:
                orig_stream.close()
            except Exception:
                pass
        out = err.getvalue()
        self.assertIn('после сбоя записи', out)
        self.assertIn('| ERROR |', out)
        self.assertNotIn('Logging error', out)

    def test_env_debug_enables_debug_level(self):
        os.environ['DARKCARNIVAL_DEBUG'] = '1'
        logging_setup.setup_logging()
        logging.getLogger('darkcarnival.envdbg').debug('debug via env')
        logging.getLogger('darkcarnival').handlers[0].flush()
        with open(self._log_file(), 'r', encoding='utf-8') as f:
            self.assertIn('debug via env', f.read())
        self.assertEqual(logging.getLogger('darkcarnival').level, logging.DEBUG)

    def test_env_log_level_overrides_debug_flag(self):
        os.environ['DARKCARNIVAL_LOG_LEVEL'] = 'WARNING'
        os.environ['DARKCARNIVAL_DEBUG'] = '1'
        logging_setup.setup_logging()
        self.assertEqual(logging.getLogger('darkcarnival').level, logging.WARNING)
        logging.getLogger('darkcarnival.envlvl').info('не пишется')
        logging.getLogger('darkcarnival.envlvl').warning('warning пишется')
        logging.getLogger('darkcarnival').handlers[0].flush()
        with open(self._log_file(), 'r', encoding='utf-8') as f:
            text = f.read()
        self.assertNotIn('не пишется', text)
        self.assertIn('warning пишется', text)

    def test_explicit_level_argument_wins_over_env(self):
        os.environ['DARKCARNIVAL_LOG_LEVEL'] = 'ERROR'
        logging_setup.setup_logging(level=logging.WARNING)
        self.assertEqual(logging.getLogger('darkcarnival').level, logging.WARNING)
        logging_setup.setup_logging(level='DEBUG', force=True)
        self.assertEqual(logging.getLogger('darkcarnival').level, logging.DEBUG)

    def test_get_logger_returns_standard_logger(self):
        self.assertIs(logging_setup.get_logger(), logging.getLogger('darkcarnival'))
        self.assertIs(logging_setup.get_logger('darkcarnival.sub'),
                      logging.getLogger('darkcarnival.sub'))

    def test_import_has_no_filesystem_side_effects(self):
        appdata = os.path.join(self.tmp, 'fake_appdata')
        os.makedirs(appdata, exist_ok=True)
        env = dict(os.environ)
        env['APPDATA'] = appdata
        env['XDG_CONFIG_HOME'] = appdata
        env['PYTHONPATH'] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [sys.executable, '-c', 'import darkcarnival.logging_setup as m; print(m.LOG_FILE_NAME)'],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('darkcarnival.log', proc.stdout)
        self.assertEqual(os.listdir(appdata), [])


if __name__ == '__main__':
    unittest.main()
