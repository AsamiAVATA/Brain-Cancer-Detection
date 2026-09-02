import os
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import pandas as pd

# Global variables
MODELS = {}
MODEL_COMPARISON = None

MODEL_INFO = {
    'VGG16': {
        'name': 'VGG16 Transfer Learning',
        'description': 'Deep convolutional network with transfer learning',
        'accuracy': 0.8431,
        'file': 'final_vgg16_model.h5',
        'type': 'keras'
    },
    'ResNet50': {
        'name': 'ResNet50',
        'description': 'Residual network with 50 layers',
        'accuracy': 0.7843,
        'file': 'final_resnet50_model.h5',
        'type': 'keras'
    },
    'MobileNetV2': {
        'name': 'MobileNetV2',
        'description': 'Lightweight efficient neural network',
        'accuracy': 0.8039,
        'file': 'final_mobilenet_model.h5',
        'type': 'keras'
    },
    'Random Forest': {
        'name': 'Random Forest Classifier',
        'description': 'Machine learning model for tumor detection',
        'accuracy': 0.89,
        'file': 'random_forest_model.pkl',
        'type': 'sklearn'
    }
}

def load_models():
    global MODELS, MODEL_COMPARISON

    try:
        # Load each model based on its type
        for model_name, info in MODEL_INFO.items():
            model_path = f'models/{info["file"]}'

            if os.path.exists(model_path):
                try:
                    if info['type'] == 'keras':
                        # Load Keras model
                        MODELS[model_name] = load_model(model_path)
                        print(f"✓ {model_name} model loaded")
                    elif info['type'] == 'sklearn':
                        # Load scikit-learn model
                        MODELS[model_name] = joblib.load(model_path)
                        print(f"✓ {model_name} model loaded")
                except Exception as e:
                    print(f"⚠ Failed to load {model_name}: {str(e)}")
            else:
                print(f"⚠ {model_name} model file not found: {model_path}")

        # Load comparison CSV
        csv_path = 'models/model_comparison.csv'
        if os.path.exists(csv_path):
            MODEL_COMPARISON = pd.read_csv(csv_path)
            print("✓ Comparison CSV loaded")

        print(f"\nTotal Models Loaded: {len(MODELS)}")

    except Exception as e:
        print("Model Loading Error:", e)

if __name__ == '__main__':
    print("Testing model loading...")
    load_models()
    print("Loaded models:", list(MODELS.keys()))