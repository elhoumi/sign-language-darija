from pathlib import Path


def resolve_assets(root):
    root = Path(root)
    model = root / 'model_best.h5'
    if not model.is_file():
        model = root / 'model training' / 'model_best.h5'
    labels = model.with_name('label_map.json')
    if not labels.is_file():
        labels = root / 'labels.json'
    return str(model), str(labels)
