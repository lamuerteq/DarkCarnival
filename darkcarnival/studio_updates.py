"""Non-blocking update checks for the Studio launcher."""
import re
import webbrowser

from . import __version__, install_update, main, updater
from .logging_utils import get_logger

RELEASES = f'https://github.com/{updater.DEFAULT_REPO}/releases'


class StudioUpdates:
    def __init__(self, root, on_change):
        self.root = root
        self.on_change = on_change
        self.handle = self.job = self.info = None
        self.checking = False
        self.allowed = True
        self.auto_install = False
        self.download = self.download_job = self.payload = self.download_error = None
        if install_update.packaged():
            install_update.cleanup()

    def configure(self, automatic, auto_install=False):
        self.auto_install = automatic and auto_install
        if not self.auto_install:
            self.cancel_download()
        if automatic:
            self.check()
        else:
            self.close()
            self.info = None
            self.on_change()

    def check(self):
        if self.checking or self.download is not None or self.payload:
            return
        # A manual check ignores the automatic preference, not environment overrides.
        self.allowed = main._updates_enabled()
        self.info = None
        if self.allowed:
            if self.handle is None or self.handle.done:
                self.handle = updater.start_check(timeout=4.0)
            self.checking = True
            self.job = self.root.after(100, self.complete)
        self.on_change()

    def complete(self):
        self.job = None
        if not self.checking:
            return
        if not self.handle.done:
            self.job = self.root.after(150, self.complete)
            return
        self.info = self.handle.info
        self.checking = False
        if self.auto_install:
            self.prepare()
        self.on_change()

    def prepare(self):
        if not self.available or not install_update.packaged() or self.download is not None or self.payload:
            return
        tag = self.info.latest or ''
        if not install_update.TAG.fullmatch(tag):
            return
        self.download_error = None
        try:
            self.download = install_update.Download(tag)
        except RuntimeError as exc:
            self.download_error = str(exc)
            self.on_change()
            return
        self.download_job = self.root.after(200,self.finish_download)
        self.on_change()

    def finish_download(self):
        self.download_job = None
        if not self.download.done.is_set():
            self.download_job = self.root.after(200,self.finish_download)
            return
        self.payload, self.download_error = self.download.payload, self.download.error
        self.download = None
        self.on_change()

    def cancel_download(self):
        if self.download is not None:
            self.download.cancel.set()
            self.download = None
        if self.download_job is not None:
            self.root.after_cancel(self.download_job)
            self.download_job = None
        self.payload = self.download_error = None

    def install(self,restart=False):
        payload = self.payload
        if not payload:
            return False
        try:
            return install_update.launch_install(payload,restart)
        except OSError:
            get_logger().exception('Не удалось запустить установку обновления')
            return False

    @property
    def available(self):
        return bool(self.info and not self.info.error and self.info.available)

    def open_release(self):
        tag = self.info.latest if self.available else None
        # Construct the URL from a tag, never launch a URL from a network response.
        url = f'{RELEASES}/tag/{tag}' if tag and re.fullmatch(r'[vV]?\d+(?:\.\d+)+', tag) else RELEASES
        return webbrowser.open(url)

    def status(self, automatic):
        if self.download_error:
            return f'Не удалось обновить: {self.download_error}'
        if self.payload:
            return ('Обновление готово. Установится при выходе из Studio.' if self.auto_install
                    else 'Обновление скачано. Нажмите «Перезапустить и обновить».')
        if self.download is not None:
            return 'Скачиваю обновление в фоне…'
        if self.checking:
            return 'Проверяю релизы GitHub…'
        if not self.allowed:
            return 'Проверки отключены переменной окружения.'
        if self.available:
            return f'Доступна версия {self.info.latest} · откройте релиз для скачивания.'
        if self.info and self.info.error:
            return f'Не удалось проверить: {self.info.error}'
        if self.info:
            return f'Установлена актуальная версия {__version__}.'
        return 'Проверю при запуске Studio.' if automatic else 'Автопроверка выключена.'

    def close(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None
        self.checking = False
        self.cancel_download()
