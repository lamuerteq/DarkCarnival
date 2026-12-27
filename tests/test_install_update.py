import hashlib
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from darkcarnival import install_update as update


class UpdateInstallTests(unittest.TestCase):
    def test_download_verifies_digest_and_never_uses_payload_urls(self):
        payload = b'MZ' + b'example Windows binary'
        digest = hashlib.sha256(payload).hexdigest()
        manifest = f'{digest}  {update.EXE}\n'.encode('ascii')
        with tempfile.TemporaryDirectory() as tmp, patch.object(update,'staging',return_value=Path(tmp)):
            with patch.object(update,'fetch',side_effect=[io.BytesIO(manifest),io.BytesIO(payload)]) as fetch:
                result = update.verified_download('v9.0.0',threading.Event())
                self.assertEqual(result.path.read_bytes(),payload)
                self.assertEqual(result.digest,digest)
                self.assertTrue(all(call.args[0].startswith('https://github.com/lamuerteq/DarkCarnival/')
                                    for call in fetch.call_args_list))
            with patch.object(update,'fetch',side_effect=[io.BytesIO(manifest),io.BytesIO(b'MZbad')]):
                with self.assertRaises(ValueError):
                    update.verified_download('v9.0.0',threading.Event())
            self.assertEqual(list(Path(tmp).iterdir()),[result.path.parent])
        self.assertFalse(update.allowed_url('https://github.com.example.com/file'))
        self.assertFalse(update.allowed_url('https://github.com@evil.example/file'))
        self.assertFalse(update.allowed_url('http://github.com/file'))

    def test_replace_keeps_old_exe_on_io_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/'original.exe'
            payload = Path(tmp)/'download.exe'
            target.write_bytes(b'old')
            payload.write_bytes(b'new')
            with patch.object(update.os,'replace',side_effect=OSError('write denied')):
                with self.assertRaises(OSError):
                    update.replace_exe(payload,target)
            self.assertEqual(target.read_bytes(),b'old')
            self.assertEqual(list(Path(tmp).glob('.studio-update-*')),[])
            update.replace_exe(payload,target)
            self.assertEqual(target.read_bytes(),b'new')
