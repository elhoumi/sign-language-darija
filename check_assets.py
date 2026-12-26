"""Lightweight input check. Does not deserialize weights."""
from asset_paths import resolve_assets
from pathlib import Path
import json
import sys


def check(root):
    path, label_file = map(Path, resolve_assets(root))
    with path.open('rb') as f:
        if f.read(8) != b'\x89HDF\r\n\x1a\n':
            raise ValueError('Expected HDF5 model header')
    labels = json.loads(label_file.read_text(encoding='utf-8'))
    if isinstance(labels, dict):
        labels = [labels[str(i)] for i in range(len(labels))]
    if not isinstance(labels, list) or not labels or not all(
            isinstance(x, str) and x.strip() for x in labels):
        raise ValueError('Expected nonempty labels with indices starting at zero')
    return len(labels)


if __name__ == '__main__':
    try:
        print('HDF5 header present. Label count:', check(Path.cwd()))
        print('Verify model compatibility and label order separately.')
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f'Asset check failed: {exc}')
