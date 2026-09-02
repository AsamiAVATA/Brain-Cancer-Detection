import os
import traceback
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2

# Use script-relative paths so Windows path escaping isn't an issue when invoked
BASE_DIR = Path(__file__).resolve().parent
MODEL_FILES = {
    'VGG16': BASE_DIR / 'models' / 'final_vgg16_model.h5',
    'ResNet50': BASE_DIR / 'models' / 'final_resnet50_model.h5',
    'MobileNetV2': BASE_DIR / 'models' / 'final_mobilenet_model.h5',
}

IMG_SIZE = (224, 224, 3)


def build_vgg16_model(input_shape=IMG_SIZE):
    base = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    model = Sequential([
        base,
        GlobalAveragePooling2D(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ], name='VGG16_Transfer')
    return model


def build_resnet50_model(input_shape=IMG_SIZE):
    base = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    model = Sequential([
        base,
        GlobalAveragePooling2D(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ], name='ResNet50_Transfer')
    return model


def build_mobilenet_model(input_shape=IMG_SIZE):
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    model = Sequential([
        base,
        GlobalAveragePooling2D(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ], name='MobileNetV2_Transfer')
    return model


if __name__ == '__main__':
    print('TensorFlow version:', tf.__version__)
    results = {}
    for name, path in MODEL_FILES.items():
        print('\n---', name, path)
        p = Path(path)
        if not p.exists():
            print('MISSING')
            results[name] = 'missing'
            continue
        try:
            if name == 'VGG16':
                model = build_vgg16_model()
            elif name == 'ResNet50':
                model = build_resnet50_model()
            else:
                model = build_mobilenet_model()

            # Try loading weights by name first
            try:
                model.load_weights(str(p), by_name=True)
                print('Loaded weights by name OK for', name)
                results[name] = 'weights_by_name_loaded'
            except Exception as e:
                print('load_weights by_name failed:', type(e).__name__, e)
                # Try full load (may fail for serialized model differences)
                try:
                    tf.keras.models.load_model(str(p))
                    print('tf.keras.models.load_model succeeded for', name)
                    results[name] = 'full_model_loaded'
                except Exception as e2:
                    print('full load failed:', type(e2).__name__, e2)
                    results[name] = f'failed: {type(e2).__name__}: {str(e2)[:200]}'
        except Exception as outer:
            print('ERROR building/loading:', type(outer).__name__)
            traceback.print_exc()
            results[name] = f'error: {type(outer).__name__}'

    print('\nSummary:')
    for k,v in results.items():
        print(k, '->', v)
