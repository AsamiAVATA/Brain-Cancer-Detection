import os
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_INFO = {
    'VGG16': 'models/final_vgg16_model.h5',
    'ResNet50': 'models/final_resnet50_model.h5',
    'MobileNetV2': 'models/final_mobilenet_model.h5',
    'Custom CNN': 'models/best_cnn_model.h5',
    'Random Forest': 'models/random_forest_model.pkl',
}

print('Verbose model load test')
print('Project root:', PROJECT_ROOT)
print()

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    tf_available = True
    print('TensorFlow available:', tf.__version__)
except ImportError:
    tf_available = False
    load_model = None
    print('TensorFlow not available. Keras models cannot be loaded.')

for name, relative_path in MODEL_INFO.items():
    path = PROJECT_ROOT / relative_path
    print('\n===', name, '===')
    print('Path:', path)

    if not path.exists():
        print('MISSING FILE')
        continue

    try:
        if name == 'Random Forest':
            import joblib
            model = joblib.load(path)
            print('Loaded scikit-learn model successfully')
        else:
            if not tf_available:
                raise RuntimeError('TensorFlow is not installed')
            model = load_model(path, compile=False)
            print('Loaded Keras model successfully')

    except Exception as exc:
        print('ERROR while loading:', type(exc).__name__)
        print(str(exc))
        print('Traceback:')
        traceback.print_exc()

print('\nDone.')
