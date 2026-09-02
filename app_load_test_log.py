import app
from datetime import datetime

LOG_PATH = 'app_load_test.log'

with open(LOG_PATH, 'a', encoding='utf-8') as log:
    log.write('\n' + '=' * 80 + '\n')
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
    log.write('=' * 80 + '\n')
print(f'Wrote log to {LOG_PATH}')
