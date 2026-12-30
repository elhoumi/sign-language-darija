"""Check class order on bundled keypoints. No held-out evaluation is implied."""
import json
from pathlib import Path
import numpy as np
from app import model, labels_display

def examples(root):
    for folder in sorted(root.iterdir()):
        files = sorted(folder.glob('*.npy'))
        if not files or folder.name.startswith('_'):
            continue
        for path in (files[0], files[len(files)//2], files[-1]):
            x = np.load(path, allow_pickle=False)
            if x.shape[0] == 126 and x.shape[1] != 126:
                x = x.T
            if x.shape[1:] != (126,) or not np.isfinite(x).all():
                raise ValueError(path)
            yield folder.name.lower().strip(), np.pad(x[:90], ((0,max(0,90-len(x))), (0,0)))

if __name__ == '__main__':
    if model is None:
        raise SystemExit('Model unavailable')
    truth, X = zip(*examples(Path('kp_dataset')))
    assert set(truth) == set(labels_display.values()) and len(truth)==42
    scores = model(np.stack(X), training=False).numpy()
    assert scores.shape == (42,14) and np.isfinite(scores).all()
    pred = scores.argmax(axis=1)
    for name, table in [('legacy', json.loads(Path('labels.json').read_text())), ('active',labels_display)]:
        hits = sum(table[i] == t for i,t in zip(pred, truth))
        print(f'{name} label matches {hits}/{len(truth)}')
    if hits != len(truth):
        raise SystemExit('Inspect model and label order')
