import app

if __name__ == '__main__':
    print('Loading models from app.py...')
    app.MODELS.clear()
    app.MODEL_COMPARISON = None
    app.PCA_TRANSFORMER = None
    app.load_models()
    print('Models loaded:')
    for name in app.MODELS:
        print('-', name)
    if not app.MODELS:
        print('No models loaded. Check if TensorFlow is installed and/or model files are present.')
