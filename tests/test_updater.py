"""Тесты проверки обновлений по GitHub Releases (без реальной сети)."""
import io
import json
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock
from urllib.error import HTTPError, URLError

import darkcarnival
from darkcarnival import updater


RELEASE_URL = 'https://github.com/lamuerteq/DarkCarnival/releases/tag/v1.2.4'
API_URL = 'https://api.github.com/repos/lamuerteq/DarkCarnival/releases/latest'


class FakeResponse:
    """Минимальный ответ urlopen: read()/close() (как у HTTPResponse)."""

    def __init__(self, body, *, read_error=None):
        if isinstance(body, (bytes, bytearray)):
            self._body = bytes(body)
        elif isinstance(body, str):
            self._body = body.encode('utf-8')
        else:
            self._body = json.dumps(body).encode('utf-8')
        self._read_error = read_error
        self.closed = False

    def read(self):
        if self._read_error is not None:
            raise self._read_error
        return self._body

    def close(self):
        self.closed = True


def _release_body(tag='v1.2.4', url=RELEASE_URL, **extra):
    data = {
        'tag_name': tag,
        'html_url': url,
        'name': f'Dark Carnival {tag}',
        'body': 'release notes',
    }
    data.update(extra)
    return data


class _NoNetworkTestCase(unittest.TestCase):
    """Страховка: в тестах запрещены любые реальные сетевые соединения."""

    def setUp(self):
        super().setUp()
        for target in ('socket.socket', 'socket.create_connection'):
            patcher = mock.patch(
                target,
                side_effect=AssertionError('real network is disabled in tests'))
            patcher.start()
            self.addCleanup(patcher.stop)
        # Изолируем тесты от DC_UPDATE_API, случайно заданной в окружении.
        env_patcher = mock.patch.dict(os.environ, {'DC_UPDATE_API': ''})
        env_patcher.start()
        self.addCleanup(env_patcher.stop)

    def _urlopen_patch(self, **kwargs):
        return mock.patch.object(updater, 'urlopen', **kwargs)


class VersionTests(_NoNetworkTestCase):
    def test_parse_version_variants(self):
        cases = {
            '1.2.3': (1, 2, 3),
            'v1.2.3': (1, 2, 3),
            'V1.2.3': (1, 2, 3),
            '  v1.10.0  ': (1, 10, 0),
            'v 1.2.3': (1, 2, 3),
            '1': (1,),
            '1.2': (1, 2),
            '0.0.0': (0, 0, 0),
            '1.2.3-rc1': (1, 2, 3),
            'v1.2.3-beta.2+build.5': (1, 2, 3),
            '1.2.3+build.7': (1, 2, 3),
            '1.2.3+5': (1, 2, 3),
            '2.0.0rc1': (2, 0, 0),
            '01.02.003': (1, 2, 3),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(updater.parse_version(text), expected)

    def test_parse_version_malformed_returns_empty_tuple(self):
        for text in ('', '   ', 'v', 'V', 'abc', 'version 1.2.4', '1.2.x',
                     'x1.2.4', '-1.2.4', '1..2', '1.2.', '.1.2', '1.2.4-',
                     '1.2.4 extra', '1,2,3', 'latest', None, 123,
                     ['1.2.4'], {'v': 1}):
            with self.subTest(text=text):
                self.assertEqual(updater.parse_version(text), ())

    def test_parse_version_too_long_is_rejected(self):
        self.assertEqual(updater.parse_version('1.' + '0' * 100), ())

    def test_is_newer_matrix(self):
        cases = [
            ('1.2.4', '1.2.3', True),
            ('v1.2.4', '1.2.3', True),
            ('1.2.4', 'v1.2.3', True),
            ('v1.2.4', 'v1.2.3', True),
            ('1.10.0', '1.9.9', True),
            ('1.9.10', '1.9.9', True),
            ('2.0.0', '1.9.9', True),
            ('1.2.0.1', '1.2', True),
            ('1.2.4-rc1', '1.2.3', True),
            ('1.2.4', '1.2.4', False),
            ('v1.2.4', '1.2.4', False),
            ('1.2.4', 'v1.2.4', False),
            ('1.2.3', '1.2.3', False),
            ('1.9.9', '1.10.0', False),
            ('1.2', '1.2.0', False),
            ('1.2.0', '1.2', False),
            ('1.2.4', '1.2.4.0', False),
            ('1.2.4', '1.2.4-rc1', False),
            ('garbage', '1.2.4', False),
            ('1.2.4', 'garbage', False),
            ('', '', False),
            (None, '1.2.4', False),
            ('1.2.4', None, False),
        ]
        for latest, current, expected in cases:
            with self.subTest(latest=latest, current=current):
                self.assertIs(updater.is_newer(latest, current), expected)

class CheckLatestTests(_NoNetworkTestCase):
    def test_update_available(self):
        response = FakeResponse(_release_body())
        with redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err, \
                self._urlopen_patch(return_value=response) as mocked:
            info = updater.check_latest(current='1.2.3')

        self.assertEqual(info, updater.UpdateInfo(
            current='1.2.3',
            latest='v1.2.4',
            url=RELEASE_URL,
            available=True,
            error=None,
        ))
        self.assertTrue(response.closed)
        self.assertEqual(out.getvalue(), '')
        self.assertEqual(err.getvalue(), '')

        mocked.assert_called_once()
        args, kwargs = mocked.call_args
        self.assertEqual(len(args), 1)
        self.assertEqual(kwargs, {'timeout': 1.5})
        request = args[0]
        self.assertEqual(request.full_url, API_URL)
        self.assertEqual(request.get_method(), 'GET')
        self.assertEqual(request.get_header('User-agent'),
                         'DarkCarnival/1.2.3')
        self.assertEqual(request.get_header('Accept'),
                         'application/vnd.github+json')

    def test_no_update_when_latest_equals_or_older(self):
        for tag in ('v1.2.3', '1.2.3', 'v1.2.2', 'v1.2', '1.2.2-rc1'):
            with self.subTest(tag=tag), \
                    self._urlopen_patch(
                        return_value=FakeResponse(_release_body(tag=tag))):
                info = updater.check_latest(current='1.2.3')
            self.assertIsNone(info.error)
            self.assertEqual(info.current, '1.2.3')
            self.assertEqual(info.latest, tag)
            self.assertEqual(info.url, RELEASE_URL)
            self.assertFalse(info.available)

    def test_latest_without_v_prefix_is_available(self):
        with self._urlopen_patch(
                return_value=FakeResponse(_release_body(tag='1.2.4'))):
            info = updater.check_latest(current='1.2.3')
        self.assertTrue(info.available)
        self.assertEqual(info.latest, '1.2.4')
        self.assertIsNone(info.error)

    def test_current_with_v_prefix(self):
        with self._urlopen_patch(
                return_value=FakeResponse(_release_body(tag='v1.2.4'))):
            info = updater.check_latest(current='v1.2.3')
        self.assertEqual(info.current, 'v1.2.3')
        self.assertTrue(info.available)

    def test_default_current_uses_package_version(self):
        version = darkcarnival.__version__
        with self._urlopen_patch(
                return_value=FakeResponse(
                    _release_body(tag=f'v{version}'))) as mocked:
            info = updater.check_latest()
        self.assertEqual(info.current, version)
        self.assertEqual(info.latest, f'v{version}')
        self.assertFalse(info.available)
        self.assertIsNone(info.error)
        request = mocked.call_args.args[0]
        self.assertEqual(request.get_header('User-agent'),
                         f'DarkCarnival/{version}')

    def test_tag_and_url_are_stripped(self):
        payload = {'tag_name': '  v1.2.4\n',
                   'html_url': f'  {RELEASE_URL}  '}
        with self._urlopen_patch(return_value=FakeResponse(payload)):
            info = updater.check_latest(current='1.2.3')
        self.assertEqual(info.latest, 'v1.2.4')
        self.assertEqual(info.url, RELEASE_URL)
        self.assertTrue(info.available)

    def test_timeout_and_repo_parameters(self):
        with self._urlopen_patch(
                return_value=FakeResponse(_release_body())) as mocked:
            info = updater.check_latest(current='1.2.3', timeout=0.25,
                                        repo='someone/other')
        self.assertTrue(info.available)
        args, kwargs = mocked.call_args
        self.assertEqual(kwargs, {'timeout': 0.25})
        self.assertEqual(
            args[0].full_url,
            'https://api.github.com/repos/someone/other/releases/latest')

    def test_env_api_override(self):
        override = 'https://updates.example.test/latest.json'
        with mock.patch.dict(os.environ, {'DC_UPDATE_API': override}), \
                self._urlopen_patch(
                    return_value=FakeResponse(_release_body())) as mocked:
            info = updater.check_latest(current='1.2.3')
        self.assertTrue(info.available)
        self.assertEqual(mocked.call_args.args[0].full_url, override)

    def test_string_response_without_close_is_supported(self):
        class MinimalResponse:
            def read(self):
                return json.dumps(_release_body())

        with self._urlopen_patch(return_value=MinimalResponse()):
            info = updater.check_latest(current='1.2.3')
        self.assertTrue(info.available)
        self.assertIsNone(info.error)

    def test_bytes_response_is_decoded_as_utf8(self):
        raw = json.dumps(_release_body(name='Обновление'),
                         ensure_ascii=False).encode('utf-8')
        with self._urlopen_patch(return_value=FakeResponse(raw)):
            info = updater.check_latest(current='1.2.3')
        self.assertTrue(info.available)

    def test_close_failure_does_not_break_success(self):
        class CloseFailsResponse(FakeResponse):
            def close(self):
                raise OSError('close failed')

        with self._urlopen_patch(
                return_value=CloseFailsResponse(_release_body())):
            info = updater.check_latest(current='1.2.3')
        self.assertTrue(info.available)
        self.assertIsNone(info.error)

    # ---- ошибки: всегда UpdateInfo(error=...), без исключений ----------

    def test_timeout_returns_error_quietly(self):
        errors = (
            TimeoutError('timed out'),
            URLError(TimeoutError('timed out')),
            URLError('timed out'),
            URLError('timeout'),
        )
        for exc in errors:
            with self.subTest(exc=exc), \
                    redirect_stdout(io.StringIO()) as out, \
                    redirect_stderr(io.StringIO()) as err, \
                    self._urlopen_patch(side_effect=exc):
                info = updater.check_latest(current='1.2.3')
            self.assertEqual(info.current, '1.2.3')
            self.assertFalse(info.available)
            self.assertIsNone(info.latest)
            self.assertIsNone(info.url)
            self.assertIn('таймаут', info.error)
            self.assertEqual(out.getvalue(), '')
            self.assertEqual(err.getvalue(), '')

    def test_urlerror_without_connection(self):
        with self._urlopen_patch(side_effect=URLError('getaddrinfo failed')):
            info = updater.check_latest(current='1.2.3')
        self.assertFalse(info.available)
        self.assertIsNone(info.latest)
        self.assertIsNone(info.url)
        self.assertIn('нет связи', info.error)

    def test_oserror_returns_error(self):
        with self._urlopen_patch(side_effect=ConnectionResetError('reset')):
            info = updater.check_latest(current='1.2.3')
        self.assertFalse(info.available)
        self.assertIn('ошибка сети', info.error)
        self.assertIn('reset', info.error)

    def test_httperror_returns_friendly_error_and_closes(self):
        for code, text in ((404, 'Not Found'), (403, 'rate limit'),
                           (500, 'Server Error')):
            with self.subTest(code=code):
                exc = HTTPError(API_URL, code, text, {}, io.BytesIO(b''))
                with self._urlopen_patch(side_effect=exc):
                    info = updater.check_latest(current='1.2.3')
                self.assertEqual(info.current, '1.2.3')
                self.assertFalse(info.available)
                self.assertIsNone(info.latest)
                self.assertIsNone(info.url)
                self.assertIn('HTTP', info.error)
                self.assertIn(str(code), info.error)
                self.assertTrue(exc.fp.closed)

    def test_invalid_json_returns_error(self):
        for raw in (b'{not json', b'', b'<html>error</html>',
                    b'\xff\xfe\x00', 'not json'):
            with self.subTest(raw=raw):
                with self._urlopen_patch(
                        return_value=FakeResponse(raw)):
                    info = updater.check_latest(current='1.2.3')
                self.assertFalse(info.available)
                self.assertIsNone(info.latest)
                self.assertIsNone(info.url)
                self.assertIn('некорректный ответ', info.error)

    def test_json_not_object_returns_error(self):
        for payload in ([], ['v1.2.4'], 'v1.2.4', 123, None, True):
            with self.subTest(payload=payload):
                with self._urlopen_patch(
                        return_value=FakeResponse(payload)):
                    info = updater.check_latest(current='1.2.3')
                self.assertFalse(info.available)
                self.assertIsNone(info.latest)
                self.assertIsNone(info.url)
                self.assertIn('некорректный ответ', info.error)

    def test_missing_or_invalid_tag_name(self):
        payloads = (
            {'html_url': RELEASE_URL},
            {'tag_name': None, 'html_url': RELEASE_URL},
            {'tag_name': '', 'html_url': RELEASE_URL},
            {'tag_name': '   ', 'html_url': RELEASE_URL},
            {'tag_name': 123, 'html_url': RELEASE_URL},
            {'tag_name': ['v1.2.4'], 'html_url': RELEASE_URL},
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                with self._urlopen_patch(
                        return_value=FakeResponse(payload)):
                    info = updater.check_latest(current='1.2.3')
                self.assertFalse(info.available)
                self.assertIsNone(info.latest)
                self.assertIsNone(info.url)
                self.assertIsNotNone(info.error)
                self.assertIn('верси', info.error.lower())

    def test_missing_or_invalid_html_url(self):
        payloads = (
            {'tag_name': 'v1.2.4'},
            {'tag_name': 'v1.2.4', 'html_url': None},
            {'tag_name': 'v1.2.4', 'html_url': ''},
            {'tag_name': 'v1.2.4', 'html_url': '   '},
            {'tag_name': 'v1.2.4', 'html_url': 42},
            {'tag_name': 'v1.2.4', 'html_url': ['x']},
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                with self._urlopen_patch(
                        return_value=FakeResponse(payload)):
                    info = updater.check_latest(current='1.2.3')
                self.assertFalse(info.available)
                self.assertEqual(info.latest, 'v1.2.4')
                self.assertIsNone(info.url)
                self.assertIsNotNone(info.error)
                self.assertIn('ссылк', info.error.lower())

    def test_unparsable_tag_name_returns_error(self):
        for tag in ('latest', 'nightly', 'v', '1.2.x'):
            with self.subTest(tag=tag):
                with self._urlopen_patch(
                        return_value=FakeResponse(_release_body(tag=tag))):
                    info = updater.check_latest(current='1.2.3')
                self.assertFalse(info.available)
                self.assertEqual(info.latest, tag)
                self.assertEqual(info.url, RELEASE_URL)
                self.assertIsNotNone(info.error)
                self.assertIn('верси', info.error.lower())

    def test_read_timeout_closes_response_and_returns_error(self):
        response = FakeResponse(b'', read_error=TimeoutError('read timed out'))
        with self._urlopen_patch(return_value=response):
            info = updater.check_latest(current='1.2.3')
        self.assertFalse(info.available)
        self.assertIn('таймаут', info.error)
        self.assertTrue(response.closed)

    def test_read_oserror_closes_response_and_returns_error(self):
        response = FakeResponse(b'',
                                read_error=ConnectionResetError('reset'))
        with self._urlopen_patch(return_value=response):
            info = updater.check_latest(current='1.2.3')
        self.assertFalse(info.available)
        self.assertIn('ошибка сети', info.error)
        self.assertTrue(response.closed)

    def test_unexpected_exception_is_swallowed(self):
        with self._urlopen_patch(side_effect=RuntimeError('boom')):
            info = updater.check_latest(current='1.2.3')
        self.assertFalse(info.available)
        self.assertIsNone(info.latest)
        self.assertIsNone(info.url)
        self.assertIn('ошибка проверки обновлений', info.error)
        self.assertIn('boom', info.error)

    def test_non_text_response_returns_error(self):
        class WeirdResponse:
            def read(self):
                return None

        with self._urlopen_patch(return_value=WeirdResponse()):
            info = updater.check_latest(current='1.2.3')
        self.assertFalse(info.available)
        self.assertIn('некорректный ответ', info.error)

    def test_error_strings_are_short_single_line(self):
        long_text = 'x' * 500 + '\nsecond line'
        with self._urlopen_patch(side_effect=RuntimeError(long_text)):
            info = updater.check_latest(current='1.2.3')
        self.assertIsNotNone(info.error)
        self.assertNotIn('\n', info.error)
        self.assertLess(len(info.error), 140)


class FormatNoticeTests(_NoNetworkTestCase):
    def test_notice_when_available(self):
        info = updater.UpdateInfo(current='1.2.3', latest='v1.2.4',
                                  url=RELEASE_URL, available=True)
        notice = updater.format_update_notice(info)
        self.assertEqual(
            notice,
            'Доступно обновление: v1.2.4 (у вас v1.2.3) — ' + RELEASE_URL)
        self.assertIn('v1.2.4', notice)
        self.assertIn('v1.2.4', notice)
        self.assertIn(RELEASE_URL, notice)
        self.assertNotIn('\n', notice)

    def test_notice_normalizes_v_prefix(self):
        info = updater.UpdateInfo(current='v1.2.3', latest='1.2.4',
                                  url=RELEASE_URL, available=True)
        self.assertEqual(
            updater.format_update_notice(info),
            'Доступно обновление: v1.2.4 (у вас v1.2.3) — ' + RELEASE_URL)

    def test_notice_none_when_not_available_or_error(self):
        cases = (
            updater.UpdateInfo(current='1.2.3'),
            updater.UpdateInfo(current='1.2.3', latest='v1.2.4',
                               url=RELEASE_URL, available=False),
            updater.UpdateInfo(current='1.2.3', latest='v1.2.4',
                               url=RELEASE_URL, available=False),
            updater.UpdateInfo(current='1.2.3', error='нет связи с GitHub'),
            updater.UpdateInfo(current='1.2.3', latest='v1.2.4',
                               url=RELEASE_URL, available=True,
                               error='сбой'),
        )
        for info in cases:
            with self.subTest(info=info):
                self.assertIsNone(updater.format_update_notice(info))

    def test_notice_none_when_available_but_fields_missing(self):
        cases = (
            updater.UpdateInfo(current='1.2.3', available=True),
            updater.UpdateInfo(current='1.2.3', latest='v1.2.4',
                               available=True),
            updater.UpdateInfo(current='1.2.3', url=RELEASE_URL,
                               available=True),
            updater.UpdateInfo(current='1.2.3', latest='  ',
                               url=RELEASE_URL, available=True),
        )
        for info in cases:
            with self.subTest(info=info):
                self.assertIsNone(updater.format_update_notice(info))

    def test_notice_none_for_none_info(self):
        self.assertIsNone(updater.format_update_notice(None))

    def test_notice_end_to_end_from_check_latest(self):
        with self._urlopen_patch(
                return_value=FakeResponse(_release_body())):
            info = updater.check_latest(current='1.2.3')
        self.assertEqual(
            updater.format_update_notice(info),
            'Доступно обновление: v1.2.4 (у вас v1.2.3) — ' + RELEASE_URL)

    def test_notice_none_end_to_end_on_error(self):
        with self._urlopen_patch(side_effect=URLError('offline')):
            info = updater.check_latest(current='1.2.3')
        self.assertIsNone(updater.format_update_notice(info))


class StartCheckTests(_NoNetworkTestCase):
    def test_start_check_runs_in_background_and_does_not_block(self):
        entered = threading.Event()
        release = threading.Event()
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured['url'] = request.full_url
            captured['timeout'] = timeout
            captured['thread'] = threading.current_thread()
            captured['thread_name'] = threading.current_thread().name
            entered.set()
            release.wait(5.0)
            return FakeResponse(_release_body())

        self.addCleanup(release.set)
        main_thread = threading.current_thread()
        with self._urlopen_patch(side_effect=fake_urlopen):
            handle = updater.start_check(current='1.2.3', timeout=0.5)
            self.assertIsInstance(handle, updater.UpdateCheckHandle)
            self.assertTrue(entered.wait(2.0))
            # Пока запрос «висит», старт уже вернулся, а результата ещё нет.
            self.assertIsNone(handle.info)
            self.assertIsNone(handle.notice())
            self.assertFalse(handle.done)
            self.assertFalse(handle.wait(0.02))
            self.assertFalse(handle.join(0.02))
            release.set()
            self.assertTrue(handle.join(2.0))

        self.assertEqual(handle.info, updater.UpdateInfo(
            current='1.2.3',
            latest='v1.2.4',
            url=RELEASE_URL,
            available=True,
            error=None,
        ))
        self.assertTrue(handle.done)
        self.assertTrue(handle.wait(0.0))
        self.assertEqual(
            handle.notice(),
            'Доступно обновление: v1.2.4 (у вас v1.2.3) — ' + RELEASE_URL)
        self.assertEqual(
            handle.notice(),
            'Доступно обновление: v1.2.4 (у вас v1.2.3) — ' + RELEASE_URL)
        self.assertEqual(captured['url'], API_URL)
        self.assertEqual(captured['timeout'], 0.5)
        self.assertIsNot(captured['thread'], main_thread)
        self.assertTrue(captured['thread'].daemon)
        self.assertEqual(captured['thread_name'],
                         'DarkCarnival-update-check')

    def test_default_current_up_to_date_gives_no_notice(self):
        version = darkcarnival.__version__
        with self._urlopen_patch(
                return_value=FakeResponse(
                    _release_body(tag=f'v{version}'))):
            handle = updater.start_check()
            self.assertTrue(handle.join(2.0))
        info = handle.info
        self.assertEqual(info.current, version)
        self.assertEqual(info.latest, f'v{version}')
        self.assertFalse(info.available)
        self.assertIsNone(info.error)
        self.assertIsNone(handle.notice())

    def test_available_update_gives_notice(self):
        with self._urlopen_patch(
                return_value=FakeResponse(_release_body(tag='v99.0.0'))):
            handle = updater.start_check(current='1.2.3')
            self.assertTrue(handle.join(2.0))
        notice = handle.notice()
        self.assertIsNotNone(notice)
        self.assertIn('v99.0.0', notice)
        self.assertIn('v1.2.4', notice)
        self.assertIn(RELEASE_URL, notice)

    def test_network_error_is_silent(self):
        with redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err:
            with self._urlopen_patch(side_effect=URLError('offline')):
                handle = updater.start_check(current='1.2.3')
                self.assertTrue(handle.join(2.0))
        self.assertIsNotNone(handle.info)
        self.assertEqual(handle.info.current, '1.2.3')
        self.assertFalse(handle.info.available)
        self.assertIsNotNone(handle.info.error)
        self.assertIsNone(handle.notice())
        self.assertEqual(out.getvalue(), '')
        self.assertEqual(err.getvalue(), '')

    def test_exception_in_check_latest_is_swallowed(self):
        with mock.patch.object(updater, 'check_latest',
                               side_effect=RuntimeError('boom')):
            handle = updater.start_check(current='1.2.3')
            self.assertTrue(handle.join(2.0))
        self.assertIsNotNone(handle.info)
        self.assertEqual(handle.info.current, '1.2.3')
        self.assertFalse(handle.info.available)
        self.assertIn('boom', handle.info.error)
        self.assertIsNone(handle.notice())

    def test_unexpected_return_type_is_handled(self):
        with mock.patch.object(updater, 'check_latest',
                               return_value={'available': True}):
            handle = updater.start_check(current='1.2.3')
            self.assertTrue(handle.join(2.0))
        self.assertFalse(handle.info.available)
        self.assertIsNotNone(handle.info.error)
        self.assertIsNone(handle.notice())

    def test_thread_start_failure_returns_error_handle(self):
        with mock.patch.object(threading.Thread, 'start',
                               side_effect=RuntimeError('no threads')):
            handle = updater.start_check(current='1.2.3')
        self.assertTrue(handle.done)
        self.assertIsNotNone(handle.info)
        self.assertEqual(handle.info.current, '1.2.3')
        self.assertFalse(handle.info.available)
        self.assertIn('no threads', handle.info.error)
        self.assertIsNone(handle.notice())
        self.assertTrue(handle.join(1.0))
        self.assertTrue(handle.wait(0.0))


if __name__ == '__main__':
    unittest.main()
