"""Независимая проверка запасного логирования в stderr.

Если папка/файл журнала недоступны (нет прав, диск, ротация), setup_logging()
не должен бросать исключения: логгер остаётся рабочим, а записи уходят в
stderr в том же формате «время | уровень | модуль | сообщение».
"""
import io
import logging
import os
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest import mock

from darkcarnival import config, logging_setup

LINE_RE = re.compile(
    r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| (?P<level>[A-Z]+) \| '
    r'(?P<name>[\w.]+) \| (?P<message>.*)$')


class _DeniedStream:
    """Поток файла, который отказывает при записи (файл стал недоступен)."""

    def write(self, _data):
        raise PermissionError('log file is not writable')

    def flush(self):
        raise PermissionError('log file is not writable')


def _detach_managed_handlers():
    pkg = logging.getLogger(logging_setup.LOGGER_NAME)
    root = logging.getLogger()
    for lg in (pkg, root):
        for handler in list(lg.handlers):
            if getattr(handler, '_darkcarnival_handler', False):
                lg.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass
    pkg.setLevel(logging.NOTSET)
    pkg.propagate = True


class LoggingFallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='dc_log_fallback_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self._env = {k: os.environ.get(k) for k in
                     (logging_setup.ENV_LEVEL, logging_setup.ENV_DEBUG)}
        for key in self._env:
            os.environ.pop(key, None)
        self.addCleanup(self._restore_env)
        self._data = mock.patch.object(config, 'data_dir', return_value=self.tmp)
        self._data.start()
        self.addCleanup(self._data.stop)
        _detach_managed_handlers()
        self.addCleanup(_detach_managed_handlers)

    def _restore_env(self):
        for key, value in self._env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _expected_log(self):
        return os.path.join(self.tmp, logging_setup.LOG_DIR_NAME,
                            logging_setup.LOG_FILE_NAME)

    def _assert_stderr_only_fallback(self, handler, level=logging.INFO):
        self.assertIsInstance(handler, logging.StreamHandler)
        self.assertNotIsInstance(handler, logging.FileHandler)
        self.assertTrue(getattr(handler, '_darkcarnival_handler', False))
        self.assertTrue(getattr(handler, '_darkcarnival_stderr', False))
        self.assertEqual(handler.level, level)
        self.assertIsNotNone(handler.formatter)
        self.assertEqual(handler.formatter._fmt, logging_setup.LOG_FORMAT)
        self.assertFalse(os.path.exists(self._expected_log()))

    def test_unwritable_log_dir_falls_back_to_stderr(self):
        err = io.StringIO()
        with mock.patch.object(os, 'makedirs',
                               side_effect=PermissionError('access denied')):
            with redirect_stderr(err):
                logger = logging_setup.setup_logging()
                self.assertIs(logger, logging.getLogger(logging_setup.LOGGER_NAME))
                logging_setup.get_logger('darkcarnival.fallback.child').info(
                    'сообщение при недоступной папке')
                # Повторный setup без force не плодит обработчики и не падает.
                logging_setup.setup_logging()
                logging_setup.get_logger('darkcarnival.fallback.child').warning(
                    'второе сообщение')
                # force пересоздаёт обработчик тем же безопасным путём.
                logging_setup.setup_logging(force=True)
                logging_setup.get_logger('darkcarnival.fallback.after_force').error(
                    'после force')
        pkg = logging.getLogger(logging_setup.LOGGER_NAME)
        self.assertEqual(len(pkg.handlers), 1)
        self._assert_stderr_only_fallback(pkg.handlers[0])
        self.assertEqual(pkg.level, logging.INFO)
        self.assertFalse(pkg.propagate)
        out = err.getvalue()
        lines = [ln for ln in out.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3, out)
        parsed = [LINE_RE.match(ln) for ln in lines]
        for m in parsed:
            self.assertIsNotNone(m, out)
        self.assertEqual([m.group('level') for m in parsed],
                         ['INFO', 'WARNING', 'ERROR'])
        self.assertEqual([m.group('name') for m in parsed],
                         ['darkcarnival.fallback.child', 'darkcarnival.fallback.child',
                          'darkcarnival.fallback.after_force'])
        self.assertEqual(parsed[0].group('message'), 'сообщение при недоступной папке')
        self.assertEqual(parsed[1].group('message'), 'второе сообщение')
        self.assertEqual(parsed[2].group('message'), 'после force')
        self.assertNotIn('Traceback', out)
        self.assertNotIn('Logging error', out)
        # Ни файла журнала, ни папки logs не появилось.
        self.assertFalse(os.path.exists(self._expected_log()))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, logging_setup.LOG_DIR_NAME)))

    def test_handler_constructor_permission_error_falls_back_to_stderr(self):
        err = io.StringIO()
        with mock.patch.object(logging_setup, 'RotatingFileHandler',
                               side_effect=PermissionError('file is locked')):
            with redirect_stderr(err):
                logger = logging_setup.setup_logging(level='WARNING')
                logger.warning('файл заперт — идём в stderr')
                logger.info('INFO скрыт уровнем WARNING')
        pkg = logging.getLogger(logging_setup.LOGGER_NAME)
        self.assertEqual(len(pkg.handlers), 1)
        handler = pkg.handlers[0]
        self._assert_stderr_only_fallback(handler, level=logging.WARNING)
        self.assertEqual(handler.level, logging.WARNING)
        self.assertEqual(pkg.level, logging.WARNING)
        out = err.getvalue()
        self.assertIn('файл заперт — идём в stderr', out)
        self.assertNotIn('INFO скрыт уровнем WARNING', out)
        m = LINE_RE.match(out.strip())
        self.assertIsNotNone(m, out)
        self.assertEqual(m.group('level'), 'WARNING')
        self.assertEqual(m.group('name'), logging_setup.LOGGER_NAME)
        self.assertFalse(os.path.exists(self._expected_log()))

    def test_handler_constructor_os_error_falls_back_to_stderr(self):
        err = io.StringIO()
        with mock.patch.object(logging_setup, 'RotatingFileHandler',
                               side_effect=OSError('disk unavailable')):
            with redirect_stderr(err):
                logger = logging_setup.setup_logging()
                logging_setup.get_logger('darkcarnival.disk').error('диск недоступен')
        pkg = logging.getLogger(logging_setup.LOGGER_NAME)
        self.assertEqual(len(pkg.handlers), 1)
        self._assert_stderr_only_fallback(pkg.handlers[0])
        out = err.getvalue()
        self.assertIn('диск недоступен', out)
        self.assertRegex(out, r'\| ERROR \| darkcarnival\.disk \|')

    def test_log_file_that_becomes_unwritable_emits_to_stderr(self):
        # Файл создаётся штатно, но запись в него срывается (например, файл
        # заблокировали/отобрали права). Запись не теряется и не роняет процесс.
        logger = logging_setup.setup_logging()
        pkg = logging.getLogger(logging_setup.LOGGER_NAME)
        self.assertEqual(len(pkg.handlers), 1)
        handler = pkg.handlers[0]
        self.assertIsInstance(handler, logging.FileHandler)
        self.assertTrue(os.path.isfile(self._expected_log()))
        orig_stream = handler.stream
        handler.stream = _DeniedStream()
        err = io.StringIO()
        try:
            with redirect_stderr(err):
                logging.getLogger('darkcarnival.unwritable').error(
                    'запись при сломанном файле')
                # Логгер остаётся рабочим и для следующей записи.
                logging.getLogger('darkcarnival.unwritable').warning(
                    'ещё одна запись')
        finally:
            handler.stream = orig_stream
        out = err.getvalue()
        self.assertIn('запись при сломанном файле', out)
        self.assertIn('ещё одна запись', out)
        self.assertIn('| ERROR | darkcarnival.unwritable |', out)
        self.assertIn('| WARNING | darkcarnival.unwritable |', out)
        self.assertNotIn('Logging error', out)
        self.assertNotIn('Traceback', out)
        self.assertEqual(len(pkg.handlers), 1)

    def test_log_paths_are_isolated_under_temp_data_dir(self):
        self.assertEqual(logging_setup.log_dir(),
                         os.path.join(self.tmp, logging_setup.LOG_DIR_NAME))
        self.assertEqual(logging_setup.log_path(), self._expected_log())
        self.assertTrue(logging_setup.log_path().startswith(self.tmp))


if __name__ == '__main__':
    unittest.main()
