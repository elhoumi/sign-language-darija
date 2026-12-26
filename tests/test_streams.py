import unittest
from types import SimpleNamespace
from flask import Flask, request
from isolated_server import Streams, install


class Tracker:
    closed = False

    def close(self):
        self.closed = True


class Cases(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        app.testing = True
        self.core = c = SimpleNamespace(app=app, model=True, labels_display={0:'test'},
                                       hands_model=None, sequence_buffer=None, SEQUENCE_LENGTH=2)

        @app.post('/api/predict')
        def predict():
            data = request.get_json()
            if data.get('reset'):
                c.sequence_buffer.clear()
            elif data['frame'] == 'fail':
                raise ValueError()
            else:
                c.sequence_buffer.append(data['frame'])
            return {'frames': list(c.sequence_buffer), 'tracker': id(c.hands_model)}

        install(c, Tracker)
        self.a, self.b = app.test_client(), app.test_client()

    def send(self, client, value):
        return client.post('/api/predict', json={'frame':value}).json

    def test_isolation(self):
        first = self.send(self.a,'A')
        second = self.send(self.b,'B')
        self.assertNotEqual(first['tracker'], second['tracker'])
        self.assertEqual(self.send(self.a,'C')['frames'], ['A','C'])
        self.assertEqual(self.send(self.a,'D')['frames'], ['C','D'])

    def test_reset(self):
        self.send(self.a,'A')
        self.send(self.b,'B')
        self.a.post('/api/predict',json={'reset':True})
        self.assertEqual(self.send(self.a,'C')['frames'], ['C'])
        self.assertEqual(self.send(self.b,'D')['frames'], ['B','D'])

    def test_errors(self):
        for data in [[], {}, {'frame':1}, {'reset':'false'}]:
            self.assertEqual(self.a.post('/api/predict',json=data).status_code,400)
        self.core.model = None
        self.assertEqual(self.a.post('/api/predict',json={'frame':'x'}).status_code,503)

    def test_cleanup(self):
        with self.assertRaises(ValueError):
            self.send(self.a,'fail')
        self.assertIsNone(self.core.sequence_buffer)
        self.assertIsNone(self.core.hands_model)

    def test_eviction(self):
        now = [0]
        pool = Streams(1,10,lambda:now[0])
        a,_ = pool.get('a',Tracker,2)
        b,_ = pool.get('b',Tracker,2)
        self.assertTrue(a.closed)
        now[0] = 10
        pool.get('b',Tracker,2)
        self.assertTrue(b.closed)
