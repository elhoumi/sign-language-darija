import base64
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
from isolated_server import install


class Routes(unittest.TestCase):
    def test_real_routes_with_stubbed_vision(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('prototype', root/'app.py')
        core = importlib.util.module_from_spec(spec)
        deps = {name: MagicMock() for name in
                ['cv2','mediapipe','tensorflow','tensorflow.keras','tensorflow.keras.models']}
        with patch.dict(sys.modules, deps):
            spec.loader.exec_module(core)
        core.extract_landmarks = lambda frame: ([0.1]*126, [])
        core.run_inference = lambda sequence: (0, 0.75, [0.75])
        client = install(core, MagicMock).test_client()
        self.assertEqual(client.get('/api/health').json['num_labels'],14)
        frame = base64.b64encode(b'stub').decode()
        for i in range(90):
            res = client.post('/api/predict',json={'frame':frame})
            self.assertEqual(res.status_code,200)
            self.assertEqual(res.json['ready'], i == 89)
        self.assertEqual(res.json['prediction_display'], core.labels_display[0])
        self.assertEqual(client.post('/api/predict',json={'reset':True}).json['buffer_size'],0)
        core.extract_landmarks = lambda frame: ([0.0]*126, [])
        for i in range(31):
            res = client.post("/api/predict",json={"frame":frame,"capture_ms":i*100})
        self.assertTrue(res.json["ready"])
        self.assertIsNone(res.json["prediction_display"])

