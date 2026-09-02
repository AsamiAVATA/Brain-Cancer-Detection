import os
import traceback
from datetime import datetime

LOG_PATH = 'run_models_output.txt'

with open(LOG_PATH, 'w', encoding='utf-8') as log:
    log.write(f'Run started: {datetime.now()}\n')
    try:
        import app
        log.write('Imported app successfully\n')
        app.MODELS.clear()
        app.MODEL_COMPARISON = None
        app.PCA_TRANSFORMER = None
        app.load_models()
        log.write(f'Loaded models: {list(app.MODELS.keys())}\n')
        for name, model in app.MODELS.items():
            log.write(f'- {name}: type={type(model)}\n')
    except Exception as exc:
        log.write('ERROR while running app:\n')
        log.write(''.join(traceback.format_exception(exc, exc, exc.__traceback__)))
    log.write(f'Run ended: {datetime.now()}\n')
