from pathlib import Path
from tensorflow.keras.models import load_model

model_files = [
    'models/final_vgg16_model.h5',
    'models/final_resnet50_model.h5',
    'models/final_mobilenet_model.h5',
    'models/best_cnn_model.h5'
]
for path in model_files:
    print('---', path)
    p = Path(path)
    if not p.exists():
        print('missing')
        continue
    try:
        model = load_model(str(p), compile=False)
        print('loaded', type(model), 'layers', len(model.layers))
    except Exception as e:
        print('error', type(e).__name__, e)
