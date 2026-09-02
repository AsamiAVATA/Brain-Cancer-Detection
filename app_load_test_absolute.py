import app
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(r'C:/Users/asami AVATA/Desktop/Brain/app_load_test_absolute.log')
with open(LOG_PATH, 'w', encoding='utf-8') as log:
    log.write('=' * 80 + '\n')
    log.write(f'Run at: {datetime.now()}\n')
    try:
        app.MODELS.clear()
        app.MODEL_COMPARISON = None
        app.PCA_TRANSFORMER = None
        app.load_models()
        log.write('Models loaded:\n')
        if app.MODELS:
            for name in app.MODELS:
                log.write(f'- {name}\n')
        else:
            log.write('No models loaded.\n')
    except Exception as exc:
        log.write('Exception during load_models:\n')
        log.write(str(exc) + '\n')
        import traceback
        traceback.print_exc(file=log)
    log.write('=' * 80 + '\n')
print(f'Wrote log to {LOG_PATH}')
