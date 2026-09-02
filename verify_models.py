import app
import os

print('PYTHON VERSION:', os.sys.version)
print('AVAILABLE MODELS:', list(app.MODEL_INFO.keys()))
app.load_models()
print('LOADED MODELS:', list(app.MODELS.keys()))
if 'Custom CNN' in app.MODELS:
    image_path = 'dataset/yes/Y1.jpg'
    print('SAMPLE IMAGE EXISTS:', os.path.exists(image_path), image_path)
    if os.path.exists(image_path):
        try:
            print('Custom CNN prediction:', app.predict_tumor(image_path, 'Custom CNN'))
        except Exception as e:
            print('Custom CNN prediction error:', e)
if 'Random Forest' in app.MODELS:
    image_path = 'dataset/yes/Y1.jpg'
    if os.path.exists(image_path):
        try:
            print('Random Forest prediction:', app.predict_tumor(image_path, 'Random Forest'))
        except Exception as e:
            print('Random Forest prediction error:', e)
