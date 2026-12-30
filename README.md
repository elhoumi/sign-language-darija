# Moroccan Sign Language → Darija

A research prototype for recognizing individual signs from camera frames and displaying Darija labels. The broader goal is to support communication through text and audio. Continuous translation, speech quality, recognition accuracy and real-world usability have not been validated. Do not rely on this prototype as an interpreter.

## [Watch the 18-second demo](demo/Ichara-Demo.mp4)

The replay shows three recorded hand landmark sequences and their predicted Darija words with audio. The samples come from this repository. They illustrate the class mapping and do not measure accuracy on new signers.

## How recognition works

The Flask backend decodes a frame with OpenCV. MediaPipe locates up to two hands. Each hand contributes 21 points with three coordinates each. Missing hands are represented by zeros. The classifier receives 90 consecutive frames of 126 values and maps its highest-scoring class through the selected label map. A score is not a guarantee of correctness. Facial expression and body posture are outside this feature representation.

## Local setup

Run commands from the repository root in a Python 3.12 Linux x86-64 virtual environment. The bundled model was loaded locally using TensorFlow CPU 2.19.1, Keras 3.13.2, NumPy 1.26.4 and MediaPipe 0.10.21.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-prototype.txt
    python check_assets.py
    python verify_model.py
    python isolated_server.py

On Windows activate with .venv\Scripts\activate instead. The app searches for model_best.h5 at the repository root first, then in `model training/`. It prefers label_map.json beside that file, falling back to the 14 entries in labels.json. The asset check only checks the header and label structure. The bundled label_map.json was reconstructed from the training encoder order and checked on 42 recordings. Only use new weights with their own exported map. 

To train from the root using the existing kp_dataset, run `python "model training/train_lstm.py"` in a disposable checkout. This can overwrite model_best.h5, model.h5 and label_map.json in the working directory. Keep the generated map and weights together. This training command has not been validated end to end. Never substitute arbitrary weights.

Open http://127.0.0.1:5000/ and check /api/health for model_loaded=true and a nonzero label count. Compare /api/labels with the training order. For a smoke test, use an authorized test clip, wait for a three-second capture and compare prediction_display with the known sign. Reset between clips.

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

## Model replay · 26 December 2026

Run `python verify_model.py` from the repository root with the bundled model. The script takes the first, middle and last filenames in lexicographic order from each of 14 class directories, then pads or trims inputs like the training script. On the 42 existing recordings, the same predictions matched 12 directory names with the legacy fallback and 42 with the reconstructed mapping. The original training map was unavailable. These samples may overlap training. This checks label alignment only. It cannot estimate recognition accuracy on new recordings or people.

The browser mirrors frames to match the training recorder and sends capture timestamps. Each window ends after about three seconds or 90 frames. Shorter sequences are zero padded. Empty windows produce no word. The legacy API without timestamps keeps its rolling 90-frame behavior. Use a single sign per window. Frame rate, lighting, signing style and camera position can affect results.

### Testing on new recordings

Use a fresh session. Record the intended word before performing a sign, reset between attempts, and count missed detections as misses. Include idle hands and out-of-vocabulary gestures. Report correct, incorrect and missing predictions for each sign separately. Keep new recordings private. Seek feedback on the vocabulary from Moroccan Sign Language users.

## Next milestones

1. Confirm the original training environment and model-specific class export.
2. Verify installation on a clean machine and publish a consented demo with limitations.
3. Evaluate on unseen signers with per-class results and unknown gestures. Invite Moroccan Sign Language users to review the vocabulary and interface.

## License and data provenance

The [MIT License](LICENSE) covers the project's original source code and documentation. The dataset, recordings, keypoint arrays, label files, evaluation data and model weights are excluded. No permission to reuse those assets is granted here. Contact the maintainer before using them. Third-party dependencies retain their own licenses.

The author reports collecting the training samples personally. The current recorder (`model training/record_keypoints.py`) saves hand landmark sequences as NumPy arrays, with 21 landmarks per hand and three coordinates per landmark. This describes the recorder, not an audit of every historical file. Do not assume that landmark data is anonymous. Keep recordings and new samples out of public commits.

See [contribution guidelines](CONTRIBUTING.md).

