# from flask import Flask, render_template, request, jsonify, send_from_directory
# import os
# import numpy as np
# import cv2
# from werkzeug.utils import secure_filename
# import tensorflow as tf
# from tensorflow.keras.models import load_model
# import pandas as pd
# import json
# from datetime import datetime
# import base64
# from io import BytesIO
# from PIL import Image
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt

# # Initialize Flask app
# app = Flask(__name__)
# app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
# app.config['UPLOAD_FOLDER'] = 'static/uploads'
# app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
# app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# # Create necessary directories
# os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
# os.makedirs('models', exist_ok=True)

# # Global variables for models
# MODELS = {}
# MODEL_COMPARISON = None
# IMG_SIZE = 224

# # Model information
# MODEL_INFO = {
#     'VGG16': {
#         'name': 'VGG16 Transfer Learning',
#         'description': 'Deep convolutional network with transfer learning',
#         'accuracy': 0.8431,
#         'file': 'final_vgg16_model.h5'
#     },
#     'Custom CNN': {
#         'name': 'Custom CNN',
#         'description': 'Custom built convolutional neural network',
#         'accuracy': 0.6667,
#         'file': 'final_custom_cnn_model.h5'
#     },
#     'ResNet50': {
#         'name': 'ResNet50',
#         'description': 'Residual network with 50 layers',
#         'accuracy': 0.7843,
#         'file': 'final_resnet50_model.h5'
#     },
#     'MobileNetV2': {
#         'name': 'MobileNetV2',
#         'description': 'Lightweight efficient neural network',
#         'accuracy': 0.8039,
#         'file': 'final_mobilenet_model.h5'
#     }
# }

# def allowed_file(filename):
#     """Check if file extension is allowed"""
#     return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# def load_models():
#     """Load all trained models"""
#     global MODELS, MODEL_COMPARISON
    
#     try:
#         # Load model comparison data
#         comparison_path = 'models/model_comparison.csv'
#         if os.path.exists(comparison_path):
#             MODEL_COMPARISON = pd.read_csv(comparison_path)
#             print("✓ Model comparison data loaded")
        
#         # Load VGG16 model (best model)
#         vgg16_path = 'models/final_vgg16_model.h5'
#         if os.path.exists(vgg16_path):
#             MODELS['VGG16'] = load_model(vgg16_path)
#             print("✓ VGG16 model loaded")
        
#         # Load other models if available
#         for model_name, info in MODEL_INFO.items():
#             if model_name != 'VGG16':
#                 model_path = f'models/{info["file"]}'
#                 if os.path.exists(model_path):
#                     try:
#                         MODELS[model_name] = load_model(model_path)
#                         print(f"✓ {model_name} model loaded")
#                     except:
#                         print(f"⚠ Could not load {model_name}")
        
#         print(f"\\nTotal models loaded: {len(MODELS)}")
        
#     except Exception as e:
#         print(f"Error loading models: {e}")

# def preprocess_image(image_path):
#     """Preprocess image for prediction"""
#     try:
#         # Read image
#         img = cv2.imread(image_path)
#         if img is None:
#             raise ValueError("Could not read image")
        
#         # Resize to model input size
#         img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
#         # Convert BGR to RGB
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
#         # Normalize pixel values
#         img = img.astype('float32') / 255.0
        
#         # Add batch dimension
#         img = np.expand_dims(img, axis=0)
        
#         return img
        
#     except Exception as e:
#         raise Exception(f"Error preprocessing image: {e}")

# def predict_tumor(image_path, model_name='VGG16'):
#     """Predict brain tumor from MRI image"""
#     try:
#         # Check if model exists
#         if model_name not in MODELS:
#             raise ValueError(f"Model {model_name} not loaded")
        
#         # Preprocess image
#         processed_img = preprocess_image(image_path)
        
#         # Get model
#         model = MODELS[model_name]
        
#         # Make prediction
#         prediction_prob = model.predict(processed_img, verbose=0)[0][0]
        
#         # Determine result
#         has_tumor = prediction_prob > 0.5
#         confidence = prediction_prob if has_tumor else (1 - prediction_prob)
        
#         result = {
#             'model': model_name,
#             'has_tumor': bool(has_tumor),
#             'prediction': 'Tumor Detected' if has_tumor else 'No Tumor Detected',
#             'confidence': float(confidence * 100),
#             'probability': float(prediction_prob * 100),
#             'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
#         }
        
#         return result
        
#     except Exception as e:
#         raise Exception(f"Prediction error: {e}")

# def generate_visualization(image_path, prediction_result):
#     """Generate visualization for prediction result"""
#     try:
#         # Read original image
#         img = cv2.imread(image_path)
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
#         # Create figure with subplots
#         fig, axes = plt.subplots(1, 2, figsize=(12, 5))
#         fig.suptitle('Brain Tumor Detection Result', fontsize=16, fontweight='bold')
        
#         # Plot original image
#         axes[0].imshow(img)
#         axes[0].set_title('Original MRI Image', fontsize=12, fontweight='bold')
#         axes[0].axis('off')
        
#         # Plot prediction result
#         result_text = prediction_result['prediction']
#         confidence = prediction_result['confidence']
#         color = 'red' if prediction_result['has_tumor'] else 'green'
        
#         axes[1].text(0.5, 0.6, result_text, 
#                     ha='center', va='center', 
#                     fontsize=20, fontweight='bold', color=color)
#         axes[1].text(0.5, 0.4, f'Confidence: {confidence:.2f}%',
#                     ha='center', va='center',
#                     fontsize=16, fontweight='bold')
#         axes[1].text(0.5, 0.2, f'Model: {prediction_result["model"]}',
#                     ha='center', va='center',
#                     fontsize=12)
#         axes[1].set_xlim(0, 1)
#         axes[1].set_ylim(0, 1)
#         axes[1].axis('off')
        
#         # Save to base64
#         buffer = BytesIO()
#         plt.tight_layout()
#         plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
#         buffer.seek(0)
#         image_base64 = base64.b64encode(buffer.read()).decode()
#         plt.close()
        
#         return image_base64
        
#     except Exception as e:
#         print(f"Visualization error: {e}")
#         return None

# # Routes
# @app.route('/favicon.ico')
# def favicon():
#     """Serve favicon to prevent 404 errors"""
#     return send_from_directory(os.path.join(app.root_path, 'static'),
#                               'favicon.ico', mimetype='image/vnd.microsoft.icon')

# @app.route('/')
# def index():
#     """Home page"""
#     return render_template('index.html', 
#                          models=MODEL_INFO,
#                          total_models=len(MODELS))

# @app.route('/about')
# def about():
#     """About page"""
#     return render_template('about.html')

# @app.route('/predict')
# def predict_page():
#     """Prediction page"""
#     return render_template('predict.html', models=MODEL_INFO)

# @app.route('/visualization')
# def visualization():
#     """Visualization page"""
#     comparison_data = None
#     if MODEL_COMPARISON is not None:
#         comparison_data = MODEL_COMPARISON.to_dict('records')
    
#     return render_template('visualization.html', 
#                          models=MODEL_INFO,
#                          comparison_data=comparison_data)

# @app.route('/api/predict', methods=['POST'])
# def api_predict():
#     """API endpoint for prediction"""
#     try:
#         # Check if file is present
#         if 'file' not in request.files:
#             return jsonify({'error': 'No file uploaded'}), 400
        
#         file = request.files['file']
        
#         if file.filename == '':
#             return jsonify({'error': 'No file selected'}), 400
        
#         if not allowed_file(file.filename):
#             return jsonify({'error': 'Invalid file type. Please upload PNG, JPG, or JPEG'}), 400
        
#         # Get selected model
#         model_name = request.form.get('model', 'VGG16')
        
#         # Save uploaded file
#         filename = secure_filename(file.filename)
#         timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
#         filename = f"{timestamp}_{filename}"
#         filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#         file.save(filepath)
        
#         # Make prediction
#         result = predict_tumor(filepath, model_name)
        
#         # Generate visualization
#         viz_base64 = generate_visualization(filepath, result)
        
#         # Add file path to result
#         result['image_url'] = f'/static/uploads/{filename}'
#         result['visualization'] = viz_base64
        
#         return jsonify(result)
        
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500

# @app.route('/api/models')
# def api_models():
#     """Get available models information"""
#     return jsonify({
#         'models': MODEL_INFO,
#         'loaded': list(MODELS.keys()),
#         'total': len(MODELS)
#     })

# @app.route('/api/comparison')
# def api_comparison():
#     """Get model comparison data"""
#     if MODEL_COMPARISON is not None:
#         return jsonify(MODEL_COMPARISON.to_dict('records'))
#     else:
#         return jsonify({'error': 'Comparison data not available'}), 404

# @app.errorhandler(404)
# def not_found(e):
#     """404 error handler"""
#     return render_template('index.html', 
#                          models=MODEL_INFO,
#                          total_models=len(MODELS)), 404

# @app.errorhandler(500)
# def server_error(e):
#     """500 error handler"""
#     return jsonify({'error': 'Internal server error'}), 500

# if __name__ == '__main__':
#     print("=" * 80)
#     print("BRAIN TUMOR DETECTION - Flask Application")
#     print("By CodeAj Marketplace")
#     print("=" * 80)
#     print("\\nLoading models...")
    
#     # Load models
#     load_models()
    
#     print("\\n" + "=" * 80)
#     print("Starting Flask server...")
#     print("=" * 80)
#     print("\\nAccess the application at: http://localhost:8080")
#     print("Press CTRL+C to quit\\n")
    
#     # Run app
#     app.run(debug=True, host='0.0.0.0', port=8080)


from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import numpy as np
import cv2
import pandas as pd
import joblib
from werkzeug.utils import secure_filename
from datetime import datetime
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# TensorFlow is optional: the app should still run with scikit-learn models.
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    tf = None
    load_model = None
    TF_AVAILABLE = False

# =====================================================
# Flask App Config
# =====================================================

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# =====================================================
# Global Variables
# =====================================================

MODELS = {}
MODEL_COMPARISON = None
PCA_TRANSFORMER = None
IMG_SIZE = 224

MODEL_INFO = {
    'VGG16': {
        'name': 'VGG16 Transfer Learning',
        'description': 'Deep convolutional network with transfer learning',
        'accuracy': 0.8431,
        'file': 'final_vgg16_model.h5',
        'type': 'keras'
    },
    'MobileNetV2': {
        'name': 'MobileNetV2',
        'description': 'Lightweight efficient neural network',
        'accuracy': 0.8039,
        'file': 'final_mobilenet_model.h5',
        'type': 'keras'
    }
}

# =====================================================
# Helpers
# =====================================================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def get_available_models():
    return {k: v for k, v in MODEL_INFO.items() if k in MODELS}


# =====================================================
# Load Model
# =====================================================

def build_keras_model(name):
    """Rebuild the training architecture (Brain_Tumor_Detection_Complete.ipynb).

    Newer Keras can't rebuild these .h5 files from their saved config (nested
    base model inside a Sequential), so we recreate the same network and load
    only the weights.
    """
    from tensorflow.keras import Input, Sequential
    from tensorflow.keras.applications import MobileNetV2, VGG16
    from tensorflow.keras.layers import (BatchNormalization, Dense, Dropout,
                                         GlobalAveragePooling2D)

    shape = (IMG_SIZE, IMG_SIZE, 3)
    if name == 'VGG16':
        base, n_trainable = VGG16(weights=None, include_top=False, input_shape=shape), 4
    else:
        base, n_trainable = MobileNetV2(weights=None, include_top=False, input_shape=shape), 20
    # Same freezing as in training, so the saved weight order matches
    for layer in base.layers[:-n_trainable]:
        layer.trainable = False

    return Sequential([
        Input(shape=shape),
        base,
        GlobalAveragePooling2D(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(1, activation='sigmoid'),
    ])


def load_models():
    global MODELS, MODEL_COMPARISON, PCA_TRANSFORMER

    try:
        # Load each model based on its type
        for model_name, info in MODEL_INFO.items():
            model_path = f'models/{info["file"]}'
            
            if os.path.exists(model_path):
                try:
                    if info['type'] == 'keras':
                        if not TF_AVAILABLE:
                            raise RuntimeError('TensorFlow not installed; cannot load Keras models.')
                        MODELS[model_name] = build_keras_model(model_name)
                        MODELS[model_name].load_weights(model_path)
                        print(f"[SUCCESS] {model_name} model loaded")
                    elif info['type'] == 'sklearn':
                        MODELS[model_name] = joblib.load(model_path)
                        print(f"[SUCCESS] {model_name} model loaded")
                except Exception as e:
                    print(f"[FAILED] Failed to load {model_name}: {str(e)}")
            else:
                print(f"[MISSING] {model_name} model file not found: {model_path}")

        # Load comparison CSV
        csv_path = 'models/model_comparison.csv'
        if os.path.exists(csv_path):
            MODEL_COMPARISON = pd.read_csv(csv_path)
            print("[SUCCESS] Comparison CSV loaded")

        # Load PCA transformer for sklearn preprocessing
        pca_path = 'models/pca_transformer.pkl'
        if os.path.exists(pca_path):
            PCA_TRANSFORMER = joblib.load(pca_path)
            print("[SUCCESS] PCA transformer loaded")
        else:
            print(f"[WARNING] PCA transformer not found: {pca_path}")

        print(f"\nTotal Models Loaded: {len(MODELS)}")

    except Exception as e:
        print("Model Loading Error:", e)


# =====================================================
# Image Preprocessing
# =====================================================

def preprocess_image(image_path, model_name='VGG16'):
    """Preprocess image based on model type"""
    img = cv2.imread(image_path)

    if img is None:
        raise Exception("Unable to read image")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # Different preprocessing for different model types
    model_type = MODEL_INFO.get(model_name, {}).get('type', 'sklearn')
    
    if model_type == 'keras':
        # For Keras models: RGB normalized to [0, 1]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
    else:
        # For scikit-learn models: RGB flattened, matching PCA training shape
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype('float32') / 255.0
        img = img.flatten().reshape(1, -1)

        # Apply PCA if transformer is available
        if model_name == 'Random Forest' and PCA_TRANSFORMER is not None:
            img = PCA_TRANSFORMER.transform(img)

    return img


# =====================================================
# Prediction
# =====================================================

def predict_tumor(image_path, model_name='VGG16'):
    try:
        if model_name not in MODELS:
            raise Exception(f"{model_name} model not loaded")

        model = MODELS[model_name]
        model_type = MODEL_INFO.get(model_name, {}).get('type', 'sklearn')

        img = preprocess_image(image_path, model_name)

        # Make prediction based on model type
        if model_type == 'keras':
            # Keras model prediction
            prediction_prob = model.predict(img, verbose=0)[0][0]
            has_tumor = prediction_prob > 0.5
            confidence = prediction_prob if has_tumor else (1 - prediction_prob)
        else:
            # scikit-learn model prediction
            prediction = model.predict(img)[0]
            has_tumor = int(prediction) == 1
            
            if hasattr(model, "predict_proba"):
                confidence = np.max(model.predict_proba(img))
            else:
                confidence = 0.95

        result = {
            'model': model_name,
            'has_tumor': bool(has_tumor),
            'prediction': 'Tumor Detected' if has_tumor else 'No Tumor Detected',
            'confidence': round(float(confidence * 100), 2),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        return result

    except Exception as e:
        raise Exception("Prediction Error: " + str(e))


# =====================================================
# Visualization
# =====================================================

def generate_visualization(image_path, prediction_result):
    try:
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].imshow(img)
        axes[0].set_title("Uploaded MRI")
        axes[0].axis("off")

        color = 'red' if prediction_result['has_tumor'] else 'green'

        axes[1].text(
            0.5, 0.6,
            prediction_result['prediction'],
            ha='center',
            fontsize=18,
            color=color,
            fontweight='bold'
        )

        axes[1].text(
            0.5, 0.4,
            f"Confidence: {prediction_result['confidence']}%",
            ha='center',
            fontsize=14
        )

        axes[1].axis("off")

        buffer = BytesIO()
        plt.tight_layout()
        plt.savefig(buffer, format='png')
        buffer.seek(0)

        image_base64 = base64.b64encode(buffer.read()).decode()
        plt.close()

        return image_base64

    except:
        return None


# =====================================================
# Routes
# =====================================================

@app.route('/')
def index():
    available_models = get_available_models()
    return render_template(
        'index.html',
        models=available_models,
        total_models=len(available_models)
    )


@app.route('/predict')
def predict_page():
    available_models = get_available_models()
    if not available_models:
        return render_template(
            'predict.html',
            models={},
            error='No models are currently available. Please check model files or install TensorFlow for Keras models.'
        )
    return render_template(
        'predict.html',
        models=available_models
    )


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/visualization')
def visualization():
    comparison_data = None

    if MODEL_COMPARISON is not None:
        comparison_data = MODEL_COMPARISON.to_dict('records')

    return render_template(
        'visualization.html',
        models=get_available_models(),
        comparison_data=comparison_data
    )


@app.route('/favicon.ico')
def favicon():
    return send_from_directory(
        os.path.join(app.root_path, 'static'),
        'favicon.ico'
    )


# =====================================================
# API Prediction
# =====================================================

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        available_models = list(MODELS.keys())
        default_model = available_models[0] if available_models else None
        model_name = request.form.get('model', default_model)

        if model_name is None or model_name not in MODELS:
            return jsonify({'error': 'No valid model available for prediction'}), 500

        filename = secure_filename(file.filename)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        result = predict_tumor(filepath, model_name)

        viz = generate_visualization(filepath, result)

        result['image_url'] = f'/static/uploads/{filename}'
        result['visualization'] = viz

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/models')
def api_models():
    return jsonify({
        'models': get_available_models(),
        'loaded': list(MODELS.keys()),
        'total': len(MODELS)
    })


# =====================================================
# Main
# =====================================================

if __name__ == '__main__':
    print("=" * 60)
    print("BRAIN TUMOR DETECTION APP")
    print("=" * 60)

    print("Loading Models...")
    load_models()

    print("Server Running: http://127.0.0.1:8080")

    app.run(debug=True, host='0.0.0.0', port=8080)
