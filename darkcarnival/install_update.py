"""Download verified release assets and atomically replace the Windows executable."""
import ctypes
import hashlib
import hmac
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import __version__, config, updater
from .logging_utils import get_logger

EXE = 'DarkCarnival-Studio-500.exe'
HASH_FILE = 'SHA256SUMS.txt'
TAG = re.compile(r'v\d+\.\d+\.\d+\Z')
MAX_EXE = 180 * 1024 * 1024
HOSTS = {'github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com'}


@dataclass(frozen=True)
class VerifiedUpdate:
    path: Path
    digest: str


def staging():
    return Path(config.data_dir())/'updates'


def packaged():
    return os.name == 'nt' and getattr(sys,'frozen',False) and Path(sys.executable).suffix.lower()=='.exe'


def cleanup():
    cutoff = time.time() - 7*24*60*60
    try:
        for path in staging().glob('studio-*'):
            if path.is_dir() and not path.is_symlink() and path.stat().st_mtime < cutoff:
                shutil.rmtree(path,ignore_errors=True)
    except OSError:
        pass


def allowed_url(url):
    parsed = urlsplit(url)
    return parsed.scheme == 'https' and parsed.netloc.lower() in HOSTS


class ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed_url(newurl):
            raise ValueError('GitHub перенаправил загрузку на неизвестный адрес')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url):
    if not allowed_url(url):
        raise ValueError('Недопустимый адрес обновления')
    request = Request(url,headers={'User-Agent':f'DarkCarnival/{__version__}'})
    return build_opener(ReleaseRedirect()).open(request,timeout=12)


def expected_digest(manifest):
    try:
        lines = manifest.decode('ascii').splitlines()
    except UnicodeError as exc:
        raise ValueError('Не удалось прочитать контрольные суммы релиза') from exc
    hashes = []
    for line in lines:
        match = re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?'+re.escape(EXE),line.strip())
        if match:
            hashes.append(match[1].lower())
    if len(hashes)!=1:
        raise ValueError('Не найдена однозначная контрольная сумма EXE')
    return hashes[0]


def verified_download(tag, canceled):
    if not TAG.fullmatch(tag) or not updater.is_newer(tag,__version__):
        raise ValueError('Неподходящая версия обновления')
    origin = f'https://github.com/{updater.DEFAULT_REPO}/releases/download/{tag}/'
    with fetch(origin+HASH_FILE) as response:
        manifest = response.read(8193)
    if len(manifest)>8192 or canceled.is_set():
        raise ValueError('Загрузка обновления отменена или манифест слишком большой')
    expected = expected_digest(manifest)
    root = staging()
    root.mkdir(parents=True,exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='studio-',dir=root))
    try:
        digest, count = hashlib.sha256(), 0
        payload = folder/EXE
        with fetch(origin+EXE) as response, payload.open('xb') as out:
            while not canceled.is_set():
                chunk = response.read(256*1024)
                if not chunk:
                    break
                count += len(chunk)
                if count > MAX_EXE:
                    raise ValueError('Файл обновления слишком большой')
                digest.update(chunk)
                out.write(chunk)
        if canceled.is_set() or not hmac.compare_digest(expected,digest.hexdigest()):
            raise ValueError('Загрузка отменена или контрольная сумма не совпала')
        with payload.open('rb') as f:
            if f.read(2)!=b'MZ':
                raise ValueError('Скачанный файл не является Windows EXE')
        return VerifiedUpdate(payload,expected)
    except BaseException:
        shutil.rmtree(folder,ignore_errors=True)
        raise


class Download:
    def __init__(self, tag):
        self.tag = tag
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.payload = self.error = None
        threading.Thread(target=self.run,daemon=True,name='Studio-download').start()

    def run(self):
        try:
            self.payload = verified_download(self.tag,self.cancel)
        except (OSError,ValueError) as exc:
            self.error = str(exc)
        finally:
            self.done.set()


def launch_install(update, restart):
    payload = update.path
    if not packaged() or not payload.is_file():
        return False
    with payload.open('rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(256*1024),b''):
            digest.update(chunk)
        if not hmac.compare_digest(update.digest,digest.hexdigest()):
            return False
    subprocess.Popen([str(payload),'--apply-studio-update',str(os.getpid()),str(Path(sys.executable).resolve()),
                      'restart' if restart else 'exit'],cwd=str(payload.parent),
                     creationflags=subprocess.CREATE_NO_WINDOW,
                     env=dict(os.environ,PYINSTALLER_RESET_ENVIRONMENT='1'))
    return True


def wait_exit(pid):
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE,wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000,False,pid)
    if not handle:
        return ctypes.get_last_error()==87  # the parent already exited
    try:
        return kernel.WaitForSingleObject(handle,90_000)==0
    finally:
        kernel.CloseHandle(handle)


def replace_exe(payload, target):
    """Stage on the target volume so a failed rename preserves the old binary."""
    fd, name = tempfile.mkstemp(prefix='.studio-update-',suffix='.exe',dir=target.parent)
    os.close(fd)
    temp = Path(name)
    try:
        shutil.copyfile(payload,temp)
        deadline = time.monotonic()+8
        while True:
            try:
                os.replace(temp,target)
                return
            except PermissionError:
                if time.monotonic()>=deadline:
                    raise
                time.sleep(.2)
    finally:
        temp.unlink(missing_ok=True)


def apply_update(args):
    if len(args)!=3 or not packaged():
        return 1
    try:
        pid, target, action = int(args[0]), Path(args[1]).resolve(strict=True), args[2]
        payload = Path(sys.executable).resolve()
        if (pid<=0 or action not in ('exit','restart') or target.suffix.lower()!='.exe'
                or payload.parent.parent!=staging().resolve() or not payload.parent.name.startswith('studio-')
                or payload.name!=EXE or target==payload):
            return 1
        if not wait_exit(pid):
            raise OSError('Предыдущая версия Studio не завершилась')
        replace_exe(payload,target)
        get_logger().info('Установлено обновление Studio %s',__version__)
        if action=='restart':
            subprocess.Popen([str(target)],cwd=str(target.parent),env=dict(os.environ,PYINSTALLER_RESET_ENVIRONMENT='1'))
        return 0
    except (OSError,ValueError):
        get_logger().exception('Не удалось установить обновление')
        try:
            ctypes.windll.user32.MessageBoxW(None,
                'Не удалось заменить EXE. Предыдущая версия доступна, если замена не завершилась. Подробности в darkcarnival.log.',
                'Dark Carnival Studio', 0x10)
        except (AttributeError,OSError):
            pass
        return 1
