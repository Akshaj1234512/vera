import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dyaplex.vendor import personaplex_lm_file
from speech_ai.model_assets import verify_asset


class PinnedAssetsTest(unittest.TestCase):
    def test_git_sidecar_identity_and_same_size_edit(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'sidecar.json'
            content = b'{"x":1}\n'
            path.write_bytes(content)
            pin = (len(content), 'git_blob_sha1', hashlib.sha1(b'blob 8\0' + content, usedforsecurity=False).hexdigest())
            self.assertEqual(verify_asset(path, pin)['git_blob_sha1'], pin[2])
            first = path.stat()
            path.write_bytes(b'{"x":2}\n')
            os.utime(path, ns=(first.st_atime_ns, first.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, 'differs from the pinned release'):
                verify_asset(path, pin)

    def test_personaplex_local_override_has_no_hub_fallback(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'model.safetensors'
            data = b'numerical fixture'
            path.write_bytes(data)
            with patch.dict(os.environ, {'VERA_PERSONAPLEX_WEIGHTS': str(path)}):
                with self.assertRaisesRegex(ValueError, '16742874000 bytes'):
                    personaplex_lm_file()
                pin = (len(data), 'sha256', hashlib.sha256(data).hexdigest())
                with patch.dict('dyaplex.vendor.PERSONAPLEX_LM', {'model.safetensors': pin}):
                    found, release = personaplex_lm_file()
                self.assertEqual(found, path)
                self.assertEqual(release['files']['model.safetensors']['sha256'], pin[2])
