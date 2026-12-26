# Moroccan Sign Language → Darija

A research prototype for recognizing individual signs from camera frames and displaying Darija labels. The broader goal is to support communication through text and audio. Continuous translation, speech quality, recognition accuracy and real-world usability have not been validated. Do not rely on this prototype as an interpreter.

## How recognition works

The Flask backend decodes a frame with OpenCV. MediaPipe locates up to two hands. Each hand contributes 21 points with three coordinates each. Missing hands are represented by zeros. The classifier receives 90 consecutive frames of 126 values and maps its highest-scoring class through the selected label map. A score is not a guarantee of correctness. Facial expression and body posture are outside this feature representation.

## Local setup

Run commands from the repository root in a Python 3.10 virtual environment. These dependency versions are a proposed starting point, pending a full model run.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-prototype.txt
    python check_assets.py
    python isolated_server.py

On Windows activate with .venv\Scripts\activate instead. The app searches for model_best.h5 at the repository root first, then in `model training/`. It prefers label_map.json beside that file, falling back to the 14 entries in labels.json. The asset check only checks the header and label structure. Verify the class order against the original training export before interpreting any prediction. 

To train from the root using the existing kp_dataset, run `python "model training/train_lstm.py"` in a disposable checkout. This can overwrite model_best.h5, model.h5 and label_map.json in the working directory. Keep the generated map and weights together. This training command has not been validated end to end. Never substitute arbitrary weights.

Open http://127.0.0.1:5000/ and check /api/health for model_loaded=true and a nonzero label count. Compare /api/labels with the training order. For a smoke test, use an authorized test clip, wait for 90 frames and compare prediction_display with the known sign. Reset between clips.

## API and session behavior

| Request | Purpose |
| --- | --- |
| GET /api/health | Check model loading and input dimensions |
| GET /api/labels | Read display and normalized labels |
| POST /api/predict | Send JSON with a base64 image string in frame, or {"reset":true} |

Both local launchers enable session isolation. Start with GET / and keep cookies across requests. Use one stream per browser session. Tabs sharing cookies share a stream. Send frames sequentially. The launcher serializes inference in one process and keeps up to eight streams. Idle streams expire after 60 seconds on the next stream lookup. A restart clears state. Requests above 4 MiB are rejected. Missing model or labels returns 503 on prediction. Importing app:app directly into a WSGI server bypasses the launcher. Avoid deploying this prototype publicly.

Keep this prototype local. Camera frames reach the Python server. Get participant consent before testing and do not upload identifiable recordings or private datasets to issues.

## Tests

    python -m pip install "Flask>=3.0,<4" numpy==1.26.4
    python -m unittest discover -s tests -v

The tests use a stand-in handler and tracker. They check isolation, reset, input validation, error cleanup and eviction. They do not measure sign recognition.

## Next milestones

1. Document data permissions, model provenance, exact training environment and class order.
2. Verify installation on a clean machine and publish a consented demo with limitations.
3. Evaluate on unseen signers with per-class results and unknown gestures. Invite Moroccan Sign Language users to review the vocabulary and interface.

## License and data provenance

The [MIT License](LICENSE) covers the project's original source code and documentation. The dataset, recordings, keypoint arrays, label files, evaluation data and model weights are excluded. No permission to reuse those assets is granted here. Contact the maintainer before using them. Third-party dependencies retain their own licenses.

The author reports collecting the training samples personally. The current recorder (`model training/record_keypoints.py`) saves hand landmark sequences as NumPy arrays, with 21 landmarks per hand and three coordinates per landmark. This describes the recorder, not an audit of every historical file. Do not assume that landmark data is anonymous. Keep recordings and new samples out of public commits.

See [contribution guidelines](CONTRIBUTING.md).
