import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from check_assets import check


class Assets(unittest.TestCase):
    def test_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(FileNotFoundError):
                check(root)
            model = root/'model_best.h5'
            model.write_bytes(b'placeholder')
            with self.assertRaises(ValueError):
                check(root)
            model.write_bytes(b'\x89HDF\r\n\x1a\n')
            labels = root/'labels.json'
            labels.write_text('{"0":"a","1":"b"}')
            self.assertEqual(check(root),2)
            labels.write_text('[""]')
            with self.assertRaises(ValueError):
                check(root)

    def test_bundled_model(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            nested = root/'model training'
            nested.mkdir()
            (nested/'model_best.h5').write_bytes(b'\x89HDF\r\n\x1a\n')
            (root/'labels.json').write_text('["fallback"]')
            self.assertEqual(check(root), 1)
            (nested/'label_map.json').write_text('{"0":"a","1":"b"}')
            self.assertEqual(check(root), 2)
