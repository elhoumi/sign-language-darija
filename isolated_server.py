"""Single-process local launcher for the existing Flask prototype."""
import os
import secrets
from collections import OrderedDict, deque
from threading import RLock
from time import monotonic

from flask import jsonify, request, session


class Streams:
    def __init__(self, limit=8, ttl=60, clock=monotonic):
        self.items = OrderedDict()
        self.limit, self.ttl, self.clock = limit, ttl, clock

    def discard(self, key):
        entry = self.items.pop(key, None)
        if entry is not None:
            entry[1].close()

    def get(self, key, factory, size):
        now = self.clock()
        for old in list(self.items):
            if now - self.items[old][0] < self.ttl:
                break
            self.discard(old)
        if key in self.items:
            _, tracker, frames = self.items.pop(key)
        else:
            if len(self.items) >= self.limit:
                self.discard(next(iter(self.items)))
            tracker, frames = factory(), deque(maxlen=size)
        self.items[key] = now, tracker, frames
        return tracker, frames


def install(core, factory):
    app = core.app
    if 'darija_streams' in app.extensions:
        raise RuntimeError('Stream isolation already installed')
    original = app.view_functions['predict']
    lock = RLock()
    pool = Streams()
    app.extensions['darija_streams'] = pool
    app.secret_key = os.getenv('DARIJA_SESSION_SECRET') or secrets.token_hex(32)
    app.config.update(MAX_CONTENT_LENGTH=4 * 1024 * 1024,
                      SESSION_COOKIE_SAMESITE='Strict', SESSION_COOKIE_HTTPONLY=True)

    @app.before_request
    def establish_stream():
        if request.path in ('/', '/api/predict') and 'stream' not in session:
            session['stream'] = secrets.token_urlsafe(24)

    def predict():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or type(data.get('reset', False)) is not bool:
            return jsonify(error='Expected JSON object with optional boolean reset'), 400
        reset = data.get('reset', False)
        if not reset:
            if not isinstance(data.get('frame'), str) or not data['frame'].strip():
                return jsonify(error='Expected a nonempty frame string'), 400
            if core.model is None or not core.labels_display:
                return jsonify(error='Model or labels unavailable', ready=False), 503
        key = session['stream']
        # The legacy handler reads module globals. Serialize the entire call,
        # including reset, and restore the defaults even on exceptions.
        with lock:
            previous = core.hands_model, core.sequence_buffer
            try:
                if reset:
                    pool.discard(key)
                    core.sequence_buffer = deque(maxlen=core.SEQUENCE_LENGTH)
                else:
                    core.hands_model, core.sequence_buffer = pool.get(
                        key, factory, core.SEQUENCE_LENGTH)
                return original()
            finally:
                core.hands_model, core.sequence_buffer = previous

    app.view_functions['predict'] = predict
    return app


if __name__ == '__main__':
    import app as core
    def new_tracker():
        return core.mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                   min_detection_confidence=0.5,
                                   min_tracking_confidence=0.5)
    install(core, new_tracker).run(host='127.0.0.1', port=5000, debug=False)
